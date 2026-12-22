"""``actuator export`` and ``actuator push``: export a trained model or share it on Hub."""

from __future__ import annotations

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

from actuator.actuators.export import ExportRefused, export_backend_native
from actuator.actuators.quantize import EXPORT_LOG, GGUF_DEFAULT, GGUF_TYPES, TORCHAO_SCHEMES
from actuator.cli._render import labelled
from actuator.cli.commands.export_helpers import (
    BLOCKED_RECORD,
    add_export_arguments,
    add_push_arguments,
    export_bundle_or_patch,
    export_kernel_kit_cli as _export_kernel_kit_cli,
    inspect_run_artifact,
    is_bundle_dir as _is_bundle_dir,
    is_harness_patch_dir as _is_harness_patch_dir,
)
from actuator.errors import ActuatorRefusal, install_command

__all__ = [
    "BLOCKED_RECORD",
    "add_export_arguments",
    "add_push_arguments",
    "export",
    "inspect_run_artifact",
    "push",
]


def _run_export_sibling(model: Path) -> Path | None:
    expanded = model.expanduser()
    if (
        expanded.exists()
        or expanded.name not in ("export-adapter", "export-native")
        or not (expanded.parent / "receipt.json").is_file()
    ):
        return None
    other = "export-native" if expanded.name == "export-adapter" else "export-adapter"
    sib = expanded.parent / other
    return (
        (model.parent / other)
        if ((sib / "config.json").is_file() or (sib / "adapter_config.json").is_file())
        else None
    )


def _model_dir(path: str, flag: str) -> Path:
    model = Path(path)
    if not ((model / "config.json").is_file() or (model / "adapter_config.json").is_file()):
        sibling = _run_export_sibling(model)
        if sibling is not None:
            raise ActuatorRefusal(
                (
                    f"{model} does not exist (this run saved {sibling}); pass {model.parent} "
                    f"or {sibling} instead."
                )
            )
        raise ActuatorRefusal(
            (
                f"{flag} {model} is not a model directory (no config.json or "
                "adapter_config.json). Give a run directory, its export-adapter or "
                "export-native directory, or any save_pretrained model or LoRA adapter "
                "directory."
            )
        )
    return model


def _blended(run: Path) -> bool:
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
                (
                    f"--cpu-moe must be 'auto' or a non-negative integer, got {raw}. Nothing "
                    "was exported."
                )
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
            (
                f"--cpu-moe must be 'auto' or a non-negative integer, got {raw!r}. Nothing "
                "was exported."
            )
        ) from exc
    if value < 0:
        raise ActuatorRefusal(
            (
                f"--cpu-moe must be 'auto' or a non-negative integer, got {value}. Nothing "
                "was exported."
            )
        )
    return value


def _precheck_export_compat(args: Any, artifact_spec: str, *, cpu_moe: str | int | None) -> None:
    from actuator.recipes import compat

    cal_data = getattr(args, "calibration_data", None)
    eval_data = getattr(args, "eval_data", None)
    block_name: str | None = None
    opts: dict[str, Any] = {}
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
        dwq = getattr(args, "dwq_cache_targets", None)
        opts = {
            "mlx_method": getattr(args, "mlx_method", "convert"),
            "q_bits": getattr(args, "q_bits", None),
            "q_mode": getattr(args, "q_mode", "affine"),
            "q_group_size": getattr(args, "q_group_size", None),
            "quant_predicate": getattr(args, "quant_predicate", None),
            "target_bpw": getattr(args, "target_bpw", None),
            "dwq_cache_targets": True if dwq is None else bool(dwq),
            "kv_quant": getattr(args, "kv_quant", None),
            "calibration_data": cal_data,
        }
    elif args.torchao:
        block_name = "export-torchao"
        opts = {"scheme": args.torchao}
    elif getattr(args, "lora_gguf", False) and "export-lora-gguf" in getattr(compat, "BLOCKS", {}):
        block_name = "export-lora-gguf"
        opts = {
            "lora_dtype": getattr(args, "lora_dtype", None) or "q8_0",
            "base_gguf": getattr(args, "base_gguf", None),
        }

    if block_name is None:
        return
    traits = compat.inspect_model_traits(artifact_spec, allow_hub=True)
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


def export(args: Any) -> int:
    """Write ARTIFACT in the requested format into ``--out``."""
    from actuator.cli import launch

    with launch.stops_on_sigterm():
        return _export(args)


def _validate_export_flags(
    args: Any, *, cpu_moe: str | int | None, want_bundle: bool, want_patch: bool
) -> None:
    target_vram = getattr(args, "target_vram", None)
    max_kld = getattr(args, "max_kld", None)
    alloc_mode = getattr(args, "alloc_mode", "imatrix") or "imatrix"
    kv_quant = getattr(args, "kv_quant", None)
    given_gguf = {
        "--quant": args.quant,
        "--imatrix": args.imatrix,
        "--ollama": args.ollama,
        "--converter": args.converter,
        "--target-vram": target_vram,
        "--max-kld": max_kld,
        "--alloc-mode": alloc_mode if alloc_mode != "imatrix" else None,
        "--allocation": getattr(args, "allocation", None),
        "--context": getattr(args, "context", None),
        "--cpu-moe": cpu_moe,
        "--eval-data": getattr(args, "eval_data", None),
        "--no-nextn": bool(getattr(args, "no_nextn", False)),
        "--mtp": bool(getattr(args, "mtp", False)),
        "--prune-experts": getattr(args, "prune_experts", None),
        "--trim-vocab": getattr(args, "trim_vocab", None),
        "--allow-unverified": bool(getattr(args, "allow_unverified", False)),
        "--allow-custom-runtime": bool(getattr(args, "allow_custom_runtime", False)),
    }
    if str(getattr(args, "calibration_mode", "full") or "full").strip().lower() == "assistant-only":
        given_gguf["--calibration-mode assistant-only"] = True
    gguf_only = [f for f, v in given_gguf.items() if v not in (None, False, "")]
    if (gguf_only) and not args.gguf:
        one = len(gguf_only) == 1
        raise ActuatorRefusal(
            (
                f"{', '.join(gguf_only)} {'goes' if one else 'go'} with --gguf, and this "
                f"export is not a GGUF. Leave {'it' if one else 'them'} out, or export "
                "--gguf. Nothing was exported."
            )
        )
    pre_t = getattr(args, "pre_transform", "none") or "none"
    alg = getattr(args, "algorithm", "rtn") or "rtn"
    vllm_only = [
        f
        for f, v in (
            ("--pre-transform", pre_t if pre_t != "none" else None),
            ("--algorithm", alg if alg != "rtn" else None),
            ("--block-size", getattr(args, "block_size", None)),
        )
        if v is not None
    ]
    if (vllm_only) and not args.vllm:
        raise ActuatorRefusal(
            (
                f"{', '.join(vllm_only)} go with --vllm, and this export is not for vLLM. "
                f"Leave {'it' if len(vllm_only) == 1 else 'them'} out, or export --vllm "
                "SCHEME. Nothing was exported."
            )
        )
    mlx_m = getattr(args, "mlx_method", "convert") or "convert"
    q_m = getattr(args, "q_mode", "affine") or "affine"
    mlx_only = [
        f
        for f, v in (
            ("--q-bits", args.q_bits),
            ("--mlx-method", mlx_m if mlx_m != "convert" else None),
            ("--q-mode", q_m if q_m != "affine" else None),
            ("--q-group-size", getattr(args, "q_group_size", None)),
            ("--quant-predicate", getattr(args, "quant_predicate", None)),
            ("--target-bpw", getattr(args, "target_bpw", None)),
            ("--dwq-cache-targets", getattr(args, "dwq_cache_targets", None)),
        )
        if v is not None
    ]
    if (mlx_only) and not args.mlx:
        raise ActuatorRefusal(
            (
                f"{', '.join(mlx_only)} go with --mlx. Leave "
                f"{'it' if len(mlx_only) == 1 else 'them'} out, or export --mlx. Nothing was "
                "exported."
            )
        )
    lg_only = [
        f
        for f, v in (
            ("--lora-dtype", getattr(args, "lora_dtype", None)),
            ("--base-gguf", getattr(args, "base_gguf", None)),
        )
        if v is not None
    ]
    if (lg_only) and not getattr(args, "lora_gguf", False):
        raise ActuatorRefusal(
            (
                f"{', '.join(lg_only)} go with --lora-gguf. Leave "
                f"{'it' if len(lg_only) == 1 else 'them'} out, or export --lora-gguf. Nothing "
                "was exported."
            )
        )
    if kv_quant is not None and args.mlx:
        raise ActuatorRefusal(
            (
                "--kv-quant is not supported on --mlx exports (MLX KV-cache quantization is "
                "applied at inference or evaluation time via `actuator eval --eval quantized "
                "--kv-quant`). Leave out --kv-quant for --mlx export. Nothing was exported."
            ),
            code="compat_conflict",
            facts={"flag": "--kv-quant", "runtime": "mlx"},
        )
    if kv_quant is not None and not (args.gguf or args.vllm):
        raise ActuatorRefusal(
            (
                "--kv-quant goes with --gguf or --vllm. Leave it out or pick a runtime. "
                "Nothing was exported."
            )
        )
    if args.gguf and args.quant and (target_vram is not None or max_kld is not None):
        flags = [
            f for f, v in (("--target-vram", target_vram), ("--max-kld", max_kld)) if v is not None
        ]
        raise ActuatorRefusal(
            (
                f"--quant cannot be combined with {' and '.join(flags)}: dynamic GGUF sizing "
                "chooses the quantization profile automatically. Leave out --quant, or leave "
                f"out {' and '.join(flags)}. Nothing was exported."
            ),
            code="compat_conflict",
            facts={"flags": ["--quant", *flags]},
        )
    if args.gguf and max_kld is not None and bool(getattr(args, "no_judge", False)):
        raise ActuatorRefusal(
            (
                "--max-kld selects the smallest GGUF profile meeting a KLD threshold, which "
                "requires KLD judging and cannot be combined with --no-judge. Leave out "
                "--no-judge, or use --target-vram / --quant instead. Nothing was exported."
            ),
            code="compat_conflict",
            facts={"flags": ["--max-kld", "--no-judge"]},
        )
    if args.gguf and kv_quant is not None:
        from actuator.recipes.compat import GGUF_KV_DTYPES

        if str(kv_quant).strip().lower() not in GGUF_KV_DTYPES:
            fp8_note = (
                " An fp8 KV cache is vLLM's (--vllm)." if "fp8" in str(kv_quant).lower() else ""
            )
            raise ActuatorRefusal(
                (
                    f"--kv-quant {kv_quant} is not a KV-cache type llama.cpp runs a GGUF "
                    f"with; it runs {', '.join(sorted(GGUF_KV_DTYPES))}.{fp8_note} Nothing "
                    "was exported."
                ),
                code="compat_conflict",
                facts={"runtime": "gguf", "kv_quant": kv_quant, "allowed": sorted(GGUF_KV_DTYPES)},
            )
    if args.ollama_replace and not args.ollama:
        raise ActuatorRefusal(
            (
                "--replace goes with --ollama NAME: it replaces the model of that name "
                "Ollama already has. Leave it out, or add --ollama NAME. Nothing was "
                "exported."
            )
        )
    if getattr(args, "acl_scope", None) is not None and not (want_bundle or want_patch):
        raise ActuatorRefusal(
            (
                "--acl-scope goes with --bundle or --harness-patch. Leave it out, or export "
                "--bundle / --harness-patch. Nothing was exported."
            )
        )


def _resolve_local_candidate(args: Any, candidate: Path, *, lora_gguf_flag: bool) -> Path:
    from actuator.actuators import quantize

    if _is_bundle_dir(candidate):
        if (candidate / "adapter" / "adapter_config.json").is_file():
            return candidate / "adapter"
        raise ActuatorRefusal(
            (
                f"{candidate} is a harness patch bundle without model weights; export it with "
                "--harness-patch or --bundle. Nothing was exported."
            )
        )
    if _is_harness_patch_dir(candidate):
        raise ActuatorRefusal(
            (
                f"{candidate} is a harness_patch artifact (no model weights); export it with "
                "--harness-patch or --bundle. Nothing was exported."
            )
        )

    is_convert_dir = (
        candidate.is_dir()
        and not (candidate / "config.json").is_file()
        and not (candidate / "adapter_config.json").is_file()
        and (
            (candidate / "convert_manifest.json").is_file() or (candidate / "gates.json").is_file()
        )
    )
    if (candidate / "receipt.json").is_file() or is_convert_dir:
        if (args.adapter or lora_gguf_flag) and (candidate / "receipt.json").is_file():
            if _blended(candidate):
                raise ActuatorRefusal(
                    (
                        "This run blended its trained model back toward the original "
                        "(transform.merge_back), so the model its gate judged is the blend, "
                        "and an adapter alone is not that model: the run keeps none. Export "
                        f"the whole model instead: actuator export {candidate} --gguf --out "
                        "<dir> (or --torchao, --vllm, --mlx). Nothing was exported."
                    )
                )
            chosen = quantize.select_run_adapter(candidate)
            if chosen is None:
                raise ActuatorRefusal(
                    (
                        f"The run in {candidate} kept no LoRA adapter: a full fine-tune or "
                        "merged-only run keeps no separate adapter. Export the trained model "
                        "instead: --gguf, --torchao, --vllm or --mlx. Nothing was exported."
                    )
                )
            return chosen
        found = quantize.kept_model(candidate)
        if found is None:
            if is_convert_dir:
                raise ActuatorRefusal(
                    (
                        f"The conversion in {candidate} kept no model to export (expected "
                        f"{candidate / 'model' / 'config.json'}). Nothing was exported."
                    )
                )
            info = inspect_run_artifact(candidate)
            if info["kind"] in ("bundle", "harness_patch"):
                flag = "--bundle" if info["kind"] == "bundle" else "--harness-patch"
                raise ActuatorRefusal(
                    (
                        f"The run in {candidate} produced a {info['kind']} artifact rather "
                        "than standalone model weights; export it with `actuator export "
                        f"{candidate} {flag} --out <dir>`. Nothing was exported."
                    )
                )
            raise ActuatorRefusal(
                (
                    f"The run in {candidate} kept no model to export (`actuator explain "
                    f"{candidate}` says how it ended). Nothing was exported."
                )
            )
        if is_convert_dir and quantize._conversion_blocked(candidate):
            quantize.refuse_held(candidate, found[0], export_anyway=args.export_anyway)
        return found[0]
    if (
        (args.adapter or lora_gguf_flag)
        and not quantize.is_adapter(candidate)
        and (candidate.parent / "receipt.json").is_file()
    ):
        parent_run = candidate.parent
        if _blended(parent_run):
            raise ActuatorRefusal(
                (
                    "This run blended its trained model back toward the original "
                    "(transform.merge_back), so the model its gate judged is the blend, and "
                    "an adapter alone is not that model: the run keeps none. Export the "
                    f"whole model instead: actuator export {candidate} --gguf --out <dir> (or "
                    f"--torchao, --vllm, --mlx), or copy {candidate} as it is. Nothing was "
                    "exported."
                )
            )
        chosen = quantize.select_run_adapter(parent_run)
        if chosen is None:
            raise ActuatorRefusal(
                (
                    f"The run in {parent_run} kept no LoRA adapter: a full fine-tune or "
                    "merged-only run keeps no separate adapter. Export the trained model "
                    "instead: --gguf, --torchao, --vllm or --mlx. Nothing was exported."
                )
            )
        return chosen
    return candidate


def _export(args: Any) -> int:
    from actuator.actuators import quantize
    from actuator.recipes.pipeline import SCORED_EXPORT

    want_bundle = bool(getattr(args, "bundle", False))
    want_patch = bool(getattr(args, "harness_patch", False))
    want_kernel_kit = (
        bool(getattr(args, "kernel_kit", False))
        or getattr(args, "export_format", None) == "kernel-kit"
    )
    lora_gguf_flag = bool(getattr(args, "lora_gguf", False))
    cpu_moe = _parse_cpu_moe(getattr(args, "cpu_moe", None))
    _validate_export_flags(args, cpu_moe=cpu_moe, want_bundle=want_bundle, want_patch=want_patch)

    raw_artifact = str(args.artifact)
    is_hub = quantize.is_hub_repo_id(raw_artifact)
    candidate = Path(raw_artifact) if is_hub else Path(raw_artifact).expanduser()
    if want_bundle or want_patch:
        return export_bundle_or_patch(
            args,
            candidate,
            format_name="harness_patch" if want_patch else "bundle",
            record_blocked=_record_blocked,
        )
    if want_kernel_kit:
        return _export_kernel_kit_cli(args, candidate)
    if args.ollama:
        quantize.refuse_without_ollama()
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            (
                f"--out {out} already exists and is not an empty directory; export writes a "
                "new one and never replaces a model. Pass a new --out."
            )
        )

    if not is_hub:
        candidate = _resolve_local_candidate(args, candidate, lora_gguf_flag=lora_gguf_flag)
    if is_hub or candidate.exists():
        _precheck_export_compat(args, raw_artifact if is_hub else str(candidate), cpu_moe=cpu_moe)
    if is_hub:
        candidate = quantize.resolve_model_source(raw_artifact)

    kept = quantize.run_adapter(candidate, export_anyway=args.export_anyway)
    model = candidate if kept is not None else _model_dir(str(candidate), "the artifact")
    if kept is None and quantize.is_adapter(model):
        model_abs = model.expanduser().absolute()
        if (model_abs.parent / "receipt.json").is_file():
            raise ActuatorRefusal(
                (
                    f"{model_abs} is inside run {model_abs.parent}, but its receipt records "
                    f"no verified digest for {model_abs.name}. Refusing to export an "
                    "unverified adapter. Nothing was exported."
                )
            )
        kept = (None, model, False)
    if kept is not None:
        run, adapter, blocked = kept
        if args.export_anyway and not blocked:
            extra = f": the run in {run} exported it itself" if run is not None else ""
            raise ActuatorRefusal(
                (
                    f"--export-anyway exports a model a run's gate blocked, and {adapter} is "
                    f"not one{extra}. Leave out --export-anyway. Nothing was exported."
                )
            )
        if args.adapter or lora_gguf_flag:
            return _write(args, adapter, out, run, blocked=blocked, adapter=adapter)
        return _write(args, adapter, out, run, blocked=blocked, kept_as=adapter)

    cand_abs = model.expanduser().absolute()
    has_receipt = (cand_abs / "receipt.json").is_file() or (
        cand_abs.name in ("export-native", SCORED_EXPORT)
        and (cand_abs.parent / "receipt.json").is_file()
    )
    associated = (
        quantize.run_export_with_state(model, export_anyway=args.export_anyway)
        if has_receipt
        else None
    )
    run, blocked = (associated[0], associated[2]) if associated is not None else (None, False)
    if associated is None:
        held = quantize.held_back_by(cand_abs)
        if held is not None:
            quantize.refuse_held(held, cand_abs, export_anyway=args.export_anyway)
            run = held
            blocked = True
    if args.export_anyway and not blocked:
        raise ActuatorRefusal(
            (
                "--export-anyway exports a model a run's gate blocked (that run's "
                f"export-native.scoring or adapter), and {model} is not one. Leave out "
                "--export-anyway. Nothing was exported."
            )
        )
    return _write(args, model, out, run, blocked=blocked)


def _prepare_runtime_cal(args: Any, whole: Path, run: Path | None) -> tuple[Any, Any, str, float]:
    from actuator.actuators import quantize

    cal_data = getattr(args, "calibration_data", None)
    cal_mode = getattr(args, "calibration_mode", "full") or "full"
    cal_mix = float(getattr(args, "calibration_mix", 0.3))
    rows = quantize.training_rows(run) if (cal_data is None and run is not None) else None
    calibration = None
    eff_cal = cal_data
    if cal_data is None and rows is not None:
        if cal_mode == "full":
            calibration = quantize.calibration_texts(
                whole, rows, chat=quantize.trained_as_chat(run, rows)
            )
        else:
            eff_cal = rows
    return calibration, eff_cal, cal_mode, cal_mix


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
    from actuator.actuators import quantize

    source = kept_as or model
    if args.gguf:
        return _gguf(args, model, out, run, blocked=blocked, kept_as=kept_as)
    if getattr(args, "lora_gguf", False):
        return _lora_gguf(
            args, adapter or model, out, run, blocked=blocked, has_adapter=adapter is not None
        )
    if args.adapter and adapter is None and run is None:
        raise ActuatorRefusal(
            (
                f"--adapter copies a LoRA adapter, and {model} is neither a LoRA adapter "
                "directory nor a run's export. Give a run directory, its export-adapter or "
                "export-native, or an adapter directory. Nothing was exported."
            )
        )
    if args.adapter and run is not None and _blended(run):
        raise ActuatorRefusal(
            (
                "This run blended its trained model back toward the original "
                "(transform.merge_back), so the model its gate judged is the blend, and an "
                "adapter alone is not that model: the run keeps none. Export the whole model "
                f"instead: actuator export {model} --gguf --out <dir> (or --torchao, --vllm, "
                f"--mlx), or copy {model} as it is. Nothing was exported."
            )
        )

    scheme = trained = None
    if args.torchao is not None:
        trained = quantize.qat_scheme(run) if run is not None else None
        scheme = args.torchao or trained
        if not scheme:
            raise ActuatorRefusal(
                (
                    f"--torchao needs a scheme: {', '.join(TORCHAO_SCHEMES)}. Without one it "
                    f"takes the scheme a run trained for (training.qat_scheme), and {model} "
                    "is not the export of such a run. Nothing was exported."
                )
            )
        quantize.torchao_ready(model, scheme, as_trained=scheme == trained)
    elif args.vllm:
        quantize.vllm_ready(model)
    elif args.mlx:
        quantize.mlx_ready(model, export_anyway=bool(args.export_anyway))

    with _whole(run, kept_as, model, out) as whole:
        if out.exists():
            out.rmdir()
        if args.merged:
            artifact = export_backend_native(whole, out, exporter=_move if kept_as else _copy)
            what = "your merged Hugging Face model"
            then = f"AutoModelForCausalLM.from_pretrained({str(out)!r}) loads it"
        elif scheme is not None:
            artifact = quantize.torchao(whole, out, scheme, as_trained=scheme == trained)
            what = f"your model, quantized to {scheme} by torchao"
            then = (
                f"AutoModelForCausalLM.from_pretrained({str(out)!r}) loads it; so does vllm serve"
            )
        elif args.vllm:
            calibration, eff_cal, cal_mode, cal_mix = _prepare_runtime_cal(args, whole, run)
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
                calibration_data=eff_cal,
                calibration_mix=cal_mix,
            )
            what = f"your model, quantized to {args.vllm} for vLLM"
            then = f"vllm serve {out}"
        elif args.mlx:
            calibration, eff_cal, cal_mode, cal_mix = _prepare_runtime_cal(args, whole, run)
            mlx_m = getattr(args, "mlx_method", "convert") or "convert"
            dwq = getattr(args, "dwq_cache_targets", None)
            artifact = quantize.mlx(
                whole,
                out,
                args.q_bits,
                method=mlx_m,
                q_mode=getattr(args, "q_mode", "affine") or "affine",
                q_group_size=getattr(args, "q_group_size", None),
                quant_predicate=getattr(args, "quant_predicate", None),
                target_bpw=getattr(args, "target_bpw", None),
                dwq_cache_targets=True if dwq is None else bool(dwq),
                calibration=calibration,
                calibration_data=eff_cal,
                calibration_mode=cal_mode,
                calibration_mix=cal_mix,
                export_anyway=bool(args.export_anyway),
            )
            bits = f", quantized to {args.q_bits} bits" if args.q_bits is not None else ""
            what = f"your model for MLX{f' ({mlx_m})' if mlx_m != 'convert' else ''}{bits}"
            then = f"mlx_lm.generate --model {out} --prompt 'Hello' (or open it in LM Studio)"
        else:
            artifact = quantize.adapter(run, out, adapter, export_anyway=bool(args.export_anyway))
            what = "the LoRA adapter, to load beside the original model"
            then = f"PEFT's PeftModel.from_pretrained(original_model, {str(out)!r}) loads it"
            if run is not None and quantize.adapter_takes_template(run, model):
                what += " once this run's chat template is copied onto it"
                then = (
                    "first copy this run's chat template onto the original model, as "
                    "training did: trl.clone_chat_template(original_model, "
                    f"AutoTokenizer.from_pretrained({str(out)!r}), {str(out)!r}); then "
                    f"{then}"
                ) + ("" if adapter is not None else f". Or use the trained model itself, {model}")

    _record_blocked(out, run, source, blocked)
    if blocked:
        what += f"; exported though the run's gate blocked it ({BLOCKED_RECORD} beside it says so)"
    if args.verbose:
        print(
            (
                f"  wrote {artifact.path}\n    {artifact.format}, {len(artifact.files)} "
                f"files, {artifact.digest}\n  next: {then}"
            )
        )
    else:
        for line in [*labelled("Saved", [f"{artifact.path} ({what})"]), *labelled("Next", [then])]:
            print(line)
    return 0


def _lora_gguf(
    args: Any, model: Path, out: Path, run: Path | None, *, blocked: bool, has_adapter: bool
) -> int:
    from actuator.compress._gguf_contracts import read_gguf_base_manifest
    from actuator.runtime.llama_server import format_llama_server_command

    if run is not None and _blended(run):
        raise ActuatorRefusal(
            (
                "This run blended its trained model back toward the original "
                "(transform.merge_back), so the model its gate judged is the blend, and an "
                "adapter alone is not that model: the run keeps none. Export the whole model "
                f"instead: actuator export {model} --gguf --out <dir>. Nothing was exported."
            )
        )
    adapter_dir = model
    if not has_adapter:
        if run is not None:
            from actuator.actuators import quantize

            selected = quantize.select_run_adapter(run)
            if selected is not None:
                if (
                    quantize.run_adapter(
                        selected, export_anyway=bool(getattr(args, "export_anyway", False))
                    )
                    is None
                    and (run / "receipt.json").is_file()
                ):
                    raise ActuatorRefusal(
                        (
                            f"{selected} is inside run {run}, but its receipt records no "
                            f"verified digest for {selected.name}. Refusing to export an "
                            "unverified adapter. Nothing was exported."
                        )
                    )
                adapter_dir = selected
        if not (adapter_dir / "adapter_config.json").is_file():
            raise ActuatorRefusal(
                (
                    "--lora-gguf converts a PEFT LoRA adapter directly to llama.cpp --lora "
                    f"GGUF (without loading a 16-bit base model), and {model} is not a LoRA "
                    "adapter directory (missing adapter_config.json). Give a LoRA run "
                    "directory, its export-adapter directory, or any PEFT LoRA adapter "
                    "directory. Nothing was exported."
                )
            )

    lora_dtype = str(getattr(args, "lora_dtype", None) or "q8_0").strip().lower()
    base_gguf = getattr(args, "base_gguf", None)
    out.mkdir(parents=True, exist_ok=True)
    try:
        from actuator.recipes.pipeline import export_peft_adapter_to_lora_gguf

        artifact = export_peft_adapter_to_lora_gguf(
            adapter_dir, out / "adapter.gguf", base_gguf=base_gguf, lora_dtype=lora_dtype
        )
    except ExportRefused as exc:
        raise ActuatorRefusal(f"{exc}. Nothing was exported.") from exc

    _record_blocked(out, run, adapter_dir, blocked)
    manifest = read_gguf_base_manifest(adapter_dir)
    base_hint = (
        str(base_gguf)
        if base_gguf
        else (
            manifest.base_gguf_paths[0]
            if (manifest and manifest.base_gguf_paths)
            else (
                manifest.base_gguf_file
                if (manifest and manifest.base_gguf_file)
                else "<base-model.gguf>"
            )
        )
    )
    what = f"your LoRA adapter for llama.cpp ({lora_dtype})" + (
        f"; exported though the run's gate blocked it ({BLOCKED_RECORD} beside it says so)"
        if blocked
        else ""
    )
    then = format_llama_server_command(base_hint, context=None, lora_gguf=artifact.path)
    if args.verbose:
        meta = artifact.metadata
        with open(artifact.path, "rb") as stream:
            file_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        print(
            (
                f"  wrote {artifact.path}\n    sha256 of {Path(artifact.path).name}: "
                f"{file_sha256}\n    GGUF v{meta['gguf_version']}, {meta['tensor_count']} "
                f"tensors, {meta.get('architecture', '?')}, {lora_dtype}\n  next: {then}"
            )
        )
    else:
        for line in [*labelled("Saved", [f"{artifact.path} ({what})"]), *labelled("Next", [then])]:
            print(line)
    return 0


@contextlib.contextmanager
def _whole(run: Path | None, adapter: Path | None, model: Path, out: Path) -> Iterator[Path]:
    if adapter is None:
        yield model
        return
    from actuator.actuators import quantize

    where = Path(os.path.abspath(out))
    staging = where.with_name(f".{where.name}.merged")
    if staging.exists():
        shutil.rmtree(staging)
    try:
        yield quantize.merged(run, adapter, staging)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _copy(source: Path, path: Path) -> None:
    shutil.copytree(source, path)


def _move(source: Path, path: Path) -> None:
    shutil.move(str(source), str(path))


def _record_blocked(out: Path, run: Path | None, model: Path, blocked: bool) -> None:
    if not blocked or run is None:
        return
    from actuator.audit.acceptance_log import record_shipgate_acceptance
    from actuator.audit.receipt import read_receipt

    receipt_doc = read_receipt(run) if (run / "receipt.json").is_file() else None
    if receipt_doc is not None:
        kept = (receipt_doc.get("export") or {}).get("kept") or {}
        note = (
            "The run's gate blocked this model's export; it was exported with `actuator "
            f"export --export-anyway`. `actuator explain {run.resolve()}` says why the gate "
            "blocked it."
        )
    else:
        kept = {}
        note = (
            f"The conversion in {run.resolve()} did not clear its export checks; this model "
            "was exported with `actuator export --export-anyway`. See `"
            f"{(run / 'gates.json').resolve()}`."
        )
    record = {
        "schema": "actuator.blocked-export/v1",
        "exported_anyway": True,
        "run": str(run.resolve()),
        "from": {"path": str(model.resolve()), "digest": kept.get("digest")},
        "note": note,
    }
    (out / BLOCKED_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if receipt_doc is not None:
        record_shipgate_acceptance(
            run,
            receipt_doc,
            override_reason="export_anyway",
            artifact_path=out.resolve(),
            ship_gate_decision="export_anyway_override",
        )


def _prepare_gguf_calibration(
    args: Any, model: Path, run: Path | None, *, auto_calibrate: bool
) -> tuple[list[Any] | None, str | Path | None, bool]:
    from actuator.actuators import quantize

    cal_data = getattr(args, "calibration_data", None)
    cal_mode = getattr(args, "calibration_mode", "full") or "full"
    calibration: list[Any] | None = None
    eff_cal: str | Path | None = cal_data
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
                (
                    "--imatrix builds the importance matrix from a run's training rows or "
                    f"--calibration-data, and {why}. Pass --calibration-data FILE, give a run "
                    "folder with local training rows, or leave out --imatrix. Nothing was "
                    "exported."
                )
            )
        if cal_mode == "full":
            calibration = quantize.calibration_texts(
                model, rows, chat=quantize.trained_as_chat(run, rows)
            )
        elif cal_mode == "assistant-only":
            from actuator.data.rows import validate as validate_rows

            calibration = list(validate_rows(rows).rows[: quantize.CALIBRATION_ROWS])
        else:
            eff_cal = rows
    elif cal_mode == "assistant-only" and cal_data is None and run is not None:
        rows = quantize.training_rows(run)
        if rows is not None:
            from actuator.data.rows import validate as validate_rows

            calibration = list(validate_rows(rows).rows[: quantize.CALIBRATION_ROWS])
    elif cal_mode != "full" and eff_cal is None and run is not None:
        eff_cal = quantize.training_rows(run)
    elif auto_calibrate and not args.imatrix and cal_data is None and run is not None:
        rows = quantize.training_rows(run)
        if rows is not None:
            calibration = quantize.calibration_texts(
                model, rows, chat=quantize.trained_as_chat(run, rows)
            )
            need_imatrix = True
    return calibration, eff_cal, need_imatrix


def _register_ollama_models(
    args: Any, out: Path, written: list[Any], names: list[str], *, log: Path | None
) -> None:
    from actuator.actuators import quantize

    ollama = shutil.which("ollama") if names else None
    taken = [] if ollama is None or args.ollama_replace else quantize.ollama_taken(names)
    if taken is None:
        create = "; ".join(
            f"ollama create {n} -f {mf}" for (_, _, mf), n in zip(written, names, strict=True)
        )
        raise ActuatorRefusal(
            (
                f"the GGUF files and their Modelfiles are in {out}, but Ollama did not answer "
                "when asked which models it has (`ollama list` failed; is it running?), so "
                f"nothing was added to it: a model it already has under {', '.join(names)} "
                f"would be replaced. Once Ollama is running, run: {create}"
            )
        )
    if taken:
        create = "; ".join(
            f"ollama create {n} -f {mf}"
            for (_, _, mf), n in zip(written, names, strict=True)
            if n in taken
        )
        raise ActuatorRefusal(
            (
                f"the GGUF files and their Modelfiles are in {out}, but Ollama now has a "
                f"model named {', '.join(taken)} (added while this export ran), so nothing "
                "was added to Ollama and nothing in it was replaced. To replace it, run: "
                f"{create}; or run the same with another name."
            ),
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
            created = subprocess.run(
                [ollama, "create", name, "-f", str(modelfile)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                check=False,
            )
            if created.returncode != 0:
                print(created.stdout, end="", file=sys.stderr)
                raise ActuatorRefusal(
                    (
                        f"the GGUF files and their Modelfiles are in {out}, but ollama create "
                        f"{name} exited {created.returncode} (its output is above). Once "
                        f"Ollama is running, run: ollama create {name} -f {modelfile}"
                    )
                )
    elif names:
        raise ActuatorRefusal(
            (
                f"the GGUF files and their Modelfiles are in {out}, but Ollama is not "
                f"installed on this computer, so {', '.join(names)} was not created. Install "
                f"it from https://ollama.com/download, then run: ollama create {names[0]} -f "
                f"{written[0][2]}"
            ),
            code="ollama_missing",
        )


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
    allow_custom = bool(getattr(args, "allow_custom_runtime", False))
    if args.quant and (target_vram is not None or max_kld is not None):
        flags = [
            f for f, v in (("--target-vram", target_vram), ("--max-kld", max_kld)) if v is not None
        ]
        raise ActuatorRefusal(
            (
                f"--quant cannot be combined with {' and '.join(flags)}: dynamic GGUF sizing "
                "chooses the quantization profile automatically. Leave out --quant, or leave "
                f"out {' and '.join(flags)}. Nothing was exported."
            ),
            code="compat_conflict",
            facts={"flags": ["--quant", *flags]},
        )
    if allocation is not None and (target_vram is not None or max_kld is not None):
        raise ActuatorRefusal(
            (
                "--allocation cannot be combined with --target-vram or --max-kld; pass "
                "either an existing allocation mask or a target budget. Nothing was exported."
            ),
            code="compat_conflict",
            facts={"flags": ["--allocation"]},
        )
    if max_kld is not None and bool(getattr(args, "no_judge", False)):
        raise ActuatorRefusal(
            (
                "--max-kld selects the smallest GGUF profile meeting a KLD threshold, which "
                "requires KLD judging and cannot be combined with --no-judge. Leave out "
                "--no-judge, or use --target-vram / --quant instead. Nothing was exported."
            ),
            code="compat_conflict",
            facts={"flags": ["--max-kld", "--no-judge"]},
        )

    types = list(
        dict.fromkeys(
            k for k in (s.strip().lower() for s in (args.quant or GGUF_DEFAULT).split(",")) if k
        )
    )
    if not types or (unknown := [k for k in types if k not in GGUF_TYPES]):
        raise ActuatorRefusal(
            (
                f"--quant {args.quant}: {', '.join(unknown) if types else 'no type'} is not "
                f"one of llama-quantize's types, which are {', '.join(GGUF_TYPES)}. Nothing "
                "was exported."
            )
        )
    names = quantize.ollama_names(args.ollama, types) if args.ollama else []
    quantize.refuse_taken_ollama(names, replace=args.ollama_replace)

    cal_mode = getattr(args, "calibration_mode", "full") or "full"
    cal_mix = float(getattr(args, "calibration_mix", 0.3))
    context = getattr(args, "context", None)
    kv_quant = getattr(args, "kv_quant", None)
    cpu_moe = _parse_cpu_moe(getattr(args, "cpu_moe", None))
    eval_data = getattr(args, "eval_data", None)
    no_nextn = bool(getattr(args, "no_nextn", False))
    mtp = bool(getattr(args, "mtp", False))
    auto_cal = any(
        x is not None for x in (target_vram, max_kld, allocation, prune_experts, trim_vocab)
    )
    calibration, eff_cal, need_imatrix = _prepare_gguf_calibration(
        args, model, run, auto_calibrate=auto_cal
    )

    if kept_as is not None:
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
            allow_custom_runtime=allow_custom,
        )
    where = Path(os.path.abspath(out))
    log = None if args.verbose else where.with_name(where.name + EXPORT_LOG)
    making = None
    if log is not None:
        desc = (
            f"dynamic GGUF ({target_vram})"
            if target_vram is not None
            else f"dynamic GGUF (max-kld {max_kld:g})"
            if max_kld is not None
            else "dynamic GGUF (allocation mask)"
            if allocation is not None
            else (
                f"{'a GGUF file' if len(types) == 1 else f'{len(types)} GGUF files'} of "
                f"{model} ({', '.join(types)})"
            )
        )
        prefix = (
            f"{desc} of {model}"
            if any(x is not None for x in (target_vram, max_kld, allocation))
            else desc
        )
        making = labelled("Making", [f"{prefix}, for Ollama and LM Studio, in {out}"])[0]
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
                calibration_data=eff_cal,
                calibration_mix=cal_mix,
                eval_data=None if args.no_judge else eval_data,
                no_nextn=no_nextn,
                mtp=mtp,
                no_judge=bool(getattr(args, "no_judge", False)),
                prune_experts=prune_experts,
                trim_vocab=trim_vocab,
                allow_unverified=allow_unverified,
                allow_custom_runtime=allow_custom,
            )
    finally:
        if out.is_dir() and any(out.iterdir()):
            _record_blocked(out, run, kept_as or model, blocked)

    _register_ollama_models(args, out, written, names, log=log)
    judged = out / "quantized.json"
    dynamic_label = (
        f"mixed-precision, <= {target_vram}"
        if target_vram is not None
        else f"mixed-precision, KLD <= {max_kld:g}"
        if max_kld is not None
        else "mixed-precision, allocation mask"
        if allocation is not None
        else None
    )
    if log is not None:
        _gguf_account(written, judged, log, names, blocked=blocked, kind_label=dynamic_label)
        return 0
    if blocked:
        print(f"  exported though the run's gate blocked it; {out / BLOCKED_RECORD} says so")
    for kind, artifact, modelfile in written:
        meta = artifact.metadata
        with open(artifact.path, "rb") as stream:
            file_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        print(
            (
                f"  wrote {artifact.path}\n    sha256 of {Path(artifact.path).name}: "
                f"{file_sha256}\n    GGUF v{meta['gguf_version']}, {meta['tensor_count']} "
                f"tensors, {dynamic_label or kind}\n  wrote {modelfile}"
            )
        )
    mask_file = out / "allocation-mask.json"
    if mask_file.is_file():
        print(f"  wrote {mask_file}: portable dynamic mixed-precision allocation mask")
    if judged.is_file():
        print(f"  wrote {judged}: each quantized file against the 16-bit model")
    for line in (
        [
            f"  next: ollama create <name> -f {mf}   (or open {art.path} in LM Studio)"
            for _, art, mf in written
        ]
        if not names
        else [f"  created the Ollama model {n}\n  next: ollama run {n}" for n in names]
    ):
        print(line)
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
    anyway = "; exported though the run's gate blocked it" if blocked else ""
    saved = [
        line
        for kind, artifact, modelfile in written
        for line in (
            f"{artifact.path} (your model, {kind_label or kind}{anyway})",
            f"{modelfile} (what Ollama reads to add it)",
        )
    ]
    if blocked:
        saved.append(
            (
                f"{Path(written[0][1].path).parent / BLOCKED_RECORD} (the record that the "
                "run's gate blocked this model)"
            )
        )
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
                f"ollama create NAME -f {mf}   (choose any NAME; or open {art.path} in LM Studio)"
                for _, art, mf in written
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
            (
                f"{model} does not exist (this run saved {sibling}); pass {model.parent} or "
                f"{sibling} instead."
            )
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
            (
                f"actuator push needs the [trl] extra ({exc.name} is not installed): "
                f"{install_command('trl')}"
            ),
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        ) from exc
    print(f"  pushed to {url}")
    return 0
