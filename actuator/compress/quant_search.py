"""Autonomous verifier-gated multi-objective quantization configuration search.

Composes Optuna >= 5 (from Actuator's ``[search]`` extra), open dynamic GGUF
allocation (:mod:`actuator.actuators.dynamic_gguf`), and cross-runtime quantized
evaluation (:mod:`actuator.eval.quantized`, measuring KLD, ``divergence_at_32``,
EOS/repetition sanity, and generation tok/s) to find the Pareto-optimal
``(target_vram_scale, alloc_mode, kv_quant, cpu_moe)`` configuration fitting
inside a target VRAM and context budget.

Speculative ``draft-head`` training is strictly excluded from fast search trials.
Pure stdlib at import time (zero top-level ``optuna`` or ``torch`` imports).
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.audit.evidence import write_with_digest
from actuator.errors import ActuatorRefusal, install_command

__all__ = [
    "DEFAULT_ALLOC_MODES",
    "DEFAULT_KV_QUANTS",
    "DEFAULT_TARGET_VRAM_SCALES",
    "SEARCH_RECEIPT_FILE",
    "SEARCH_SCHEMA",
    "QuantSearchResult",
    "SearchTrialResult",
    "build_search_space",
    "compute_pareto_frontier",
    "search_quant_config",
    "select_best_trial",
]

SEARCH_SCHEMA = "actuator.compress_search/v1"
SEARCH_RECEIPT_FILE = "search_receipt.json"
DEFAULT_KV_QUANTS: tuple[str, ...] = ("f16", "q8_0", "q4_0")
DEFAULT_ALLOC_MODES: tuple[str, ...] = ("imatrix", "kl-surrogate")
DEFAULT_TARGET_VRAM_SCALES: tuple[float, ...] = (0.85, 0.92, 0.98)


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


@dataclass(frozen=True)
class SearchTrialResult:
    """Measured outcome of one quantization-configuration search trial."""

    trial_number: int
    target_vram_scale: float
    alloc_mode: str
    kv_quant: str
    cpu_moe: int | str
    kld_mean: float | None
    generated_tokens_per_second: float | None
    prompt_tokens_per_second: float | None
    divergence_at_32: float | None
    eos_sanity_passed: bool
    total_vram_bytes: int | None
    target_vram_bytes: int
    feasible: bool
    resolved_cpu_moe: int | None = None
    gpu_weight_bytes: int | None = None
    artifact_dir: str | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "trial_number": self.trial_number,
            "params": {
                "target_vram_scale": _finite_float(self.target_vram_scale),
                "alloc_mode": self.alloc_mode,
                "kv_quant": self.kv_quant,
                "cpu_moe": self.cpu_moe,
            },
            "metrics": {
                "kld_mean": _finite_float(self.kld_mean),
                "generated_tokens_per_second": _finite_float(self.generated_tokens_per_second),
                "prompt_tokens_per_second": _finite_float(self.prompt_tokens_per_second),
                "divergence_at_32": _finite_float(self.divergence_at_32),
                "eos_sanity_passed": bool(self.eos_sanity_passed),
                "resolved_cpu_moe": self.resolved_cpu_moe,
                "gpu_weight_bytes": self.gpu_weight_bytes,
                "total_vram_bytes": self.total_vram_bytes,
                "target_vram_bytes": self.target_vram_bytes,
            },
            "feasible": bool(self.feasible),
            "artifact_dir": self.artifact_dir,
            "error": self.error,
        }


@dataclass(frozen=True)
class QuantSearchResult:
    """Final receipt summary from :func:`search_quant_config`."""

    out_dir: Path
    receipt_path: Path
    winning_artifact: Path | None
    best_trial: dict[str, Any] | None
    pareto_frontier: tuple[dict[str, Any], ...]
    trials: tuple[dict[str, Any], ...]


def _require_optuna() -> Any:
    """Import Optuna >= 5 lazily or refuse cleanly with the ``[search]`` install line."""
    if importlib.util.find_spec("optuna") is None:
        cmd = install_command("search")
        raise ActuatorRefusal(
            f"actuator compress search requires Optuna >= 5 (install Actuator's search extra: {cmd}). "
            "Nothing was written.",
            code="addon_missing",
            facts={"addon": "search", "package": "optuna"},
            remedies=({"command": cmd},),
        )
    import optuna

    raw_ver = str(getattr(optuna, "__version__", "0"))
    try:
        major = int(raw_ver.split(".", 1)[0])
    except ValueError:
        major = 0
    if major < 5:
        cmd = install_command("search")
        raise ActuatorRefusal(
            f"actuator compress search requires Optuna >= 5, found optuna=={raw_ver}. "
            f"Upgrade with: {cmd}. Nothing was written.",
            code="addon_missing",
            facts={"addon": "search", "package": "optuna", "found_version": raw_ver},
            remedies=({"command": cmd},),
        )
    return optuna


def build_search_space(
    traits: Any,
    *,
    has_calibration: bool,
    kv_quants: Sequence[str] | None = None,
    target_vram_scales: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Build the discrete search space for fast GGUF quantization trials.

    Searches only parameters that directly control the generated dynamic GGUF artifact
    and serving memory (``alloc_modes``, ``kv_quants``, ``cpu_moe``, ``target_vram_scales``).
    Excludes ``draft-head`` strictly and filters quantized KV cache dtypes when
    ``head_dim`` is not divisible by 32.
    """
    from actuator.actuators import dynamic_gguf

    alloc_modes = list(DEFAULT_ALLOC_MODES) if has_calibration else ["imatrix"]

    requested_kv = tuple(kv_quants) if kv_quants else DEFAULT_KV_QUANTS
    head_dim = getattr(traits, "head_dim", None)
    kv_choices: list[str] = []
    for kv in requested_kv:
        norm = str(kv).strip().lower()
        if norm not in dynamic_gguf.KV_QUANT_BYTES:
            raise ActuatorRefusal(
                f"Unsupported KV cache quant {kv!r} for GGUF search; choose from "
                f"{sorted(dynamic_gguf.KV_QUANT_BYTES)}. Nothing was written.",
                code="compat_conflict",
                facts={"kv_quant": kv},
            )
        if norm not in ("f16", "bf16", "f32") and isinstance(head_dim, int) and head_dim % 32 != 0:
            continue
        if norm not in kv_choices:
            kv_choices.append(norm)
    if not kv_choices:
        kv_choices = ["f16"]

    raw_scales = tuple(target_vram_scales) if target_vram_scales else DEFAULT_TARGET_VRAM_SCALES
    scale_choices: list[float] = []
    for scale in raw_scales:
        fscale = _finite_float(scale)
        if fscale is None or not (0.0 < fscale <= 1.0):
            raise ActuatorRefusal(
                f"target_vram_scales entries must be finite floats in (0, 1], got {scale!r}. "
                "Nothing was written.",
                code="compat_conflict",
                facts={"target_vram_scale": scale},
            )
        if fscale not in scale_choices:
            scale_choices.append(fscale)
    if not scale_choices:
        scale_choices = list(DEFAULT_TARGET_VRAM_SCALES)

    is_moe = bool(getattr(traits, "is_moe", False))
    cpu_moe_choices: list[int | str] = ["auto", 0] if is_moe else [0]
    return {
        "alloc_modes": alloc_modes,
        "kv_quants": kv_choices,
        "cpu_moe": cpu_moe_choices,
        "target_vram_scales": scale_choices,
    }


def compute_pareto_frontier(trials: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute the non-dominated Pareto frontier for ``(minimize kld_mean, maximize tok/s)``."""
    feasible: list[dict[str, Any]] = []
    for item in trials:
        if not item.get("feasible"):
            continue
        metrics = item.get("metrics") or {}
        kld = metrics.get("kld_mean")
        tps = metrics.get("generated_tokens_per_second")
        if (
            isinstance(kld, (int, float))
            and isinstance(tps, (int, float))
            and math.isfinite(float(kld))
            and math.isfinite(float(tps))
        ):
            feasible.append(dict(item))

    frontier: list[dict[str, Any]] = []
    for idx, cand in enumerate(feasible):
        c_kld = float(cand["metrics"]["kld_mean"])
        c_tps = float(cand["metrics"]["generated_tokens_per_second"])
        dominated = False
        for jdx, other in enumerate(feasible):
            if idx == jdx:
                continue
            o_kld = float(other["metrics"]["kld_mean"])
            o_tps = float(other["metrics"]["generated_tokens_per_second"])
            if o_kld <= c_kld and o_tps >= c_tps and (o_kld < c_kld or o_tps > c_tps):
                dominated = True
                break
        if not dominated:
            frontier.append(cand)

    frontier.sort(
        key=lambda t: (
            float(t["metrics"]["kld_mean"]),
            -float(t["metrics"]["generated_tokens_per_second"]),
        )
    )
    return frontier


def select_best_trial(pareto: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Choose the best winning configuration from the Pareto frontier (lowest KLD, then highest tok/s)."""
    if not pareto:
        return None
    ranked = sorted(
        (dict(item) for item in pareto),
        key=lambda t: (
            float(t["metrics"]["kld_mean"]),
            -float(t["metrics"]["generated_tokens_per_second"]),
        ),
    )
    return ranked[0]


def _extract_eval_metrics(quantized_doc: Mapping[str, Any]) -> dict[str, Any]:
    files = quantized_doc.get("files") or ()
    entry = files[0] if files and isinstance(files[0], Mapping) else {}
    sanity = entry.get("sanity") if isinstance(entry.get("sanity"), Mapping) else {}
    div = entry.get("divergence_at_32")
    div_val: float | None = None
    if isinstance(div, Mapping):
        raw = div.get("mean_divergence")
        if raw is None:
            raw = div.get("divergence_rate")
        if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
            div_val = float(raw)
    elif isinstance(div, (int, float)) and math.isfinite(float(div)):
        div_val = float(div)

    kld_raw = entry.get("kld_mean")
    kld = float(kld_raw) if isinstance(kld_raw, (int, float)) and math.isfinite(float(kld_raw)) else None
    tps_raw = entry.get("generated_tokens_per_second")
    tps = float(tps_raw) if isinstance(tps_raw, (int, float)) and math.isfinite(float(tps_raw)) else None
    ptps_raw = entry.get("prompt_tokens_per_second")
    ptps = float(ptps_raw) if isinstance(ptps_raw, (int, float)) and math.isfinite(float(ptps_raw)) else None
    eos_ok = bool(sanity.get("passed", True)) if sanity else True
    return {
        "kld_mean": kld,
        "generated_tokens_per_second": tps,
        "prompt_tokens_per_second": ptps,
        "divergence_at_32": div_val,
        "eos_sanity_passed": eos_ok,
    }


def _read_allocation_mask_doc(export_dir: Path) -> dict[str, Any] | None:
    mask_path = export_dir / "allocation-mask.json"
    if not mask_path.is_file():
        return None
    try:
        loaded = json.loads(mask_path.read_text(encoding="utf-8"))
        return dict(loaded) if isinstance(loaded, Mapping) else None
    except (OSError, ValueError):
        return None


def _estimate_total_vram_bytes(
    gguf_file: Path,
    *,
    context: int,
    kv_quant: str,
    gpu_weight_bytes: int | None = None,
) -> int:
    """Compute total GPU VRAM bytes (GPU-resident weights + KV cache + runtime compute reserve)."""
    from actuator.actuators import dynamic_gguf

    gguf_file = Path(gguf_file)
    file_bytes = gguf_file.stat().st_size if gguf_file.is_file() else 0
    weights_on_gpu = file_bytes if gpu_weight_bytes is None else max(0, int(gpu_weight_bytes))
    inventory = dynamic_gguf.read_gguf_inventory(gguf_file)
    kv_bytes = int(
        dynamic_gguf.estimate_kv_cache_bytes(
            inventory,
            context_length=context,
            kv_quant=kv_quant,
        )
    )
    reserve = int(
        dynamic_gguf.estimate_runtime_overhead_bytes(
            inventory,
            context_length=context,
        )
    )
    return int(weights_on_gpu + kv_bytes + reserve)


def _resolve_trial_vram_and_cpu_moe(
    gguf_file: Path,
    export_dir: Path,
    *,
    candidate_vram_bytes: int,
    context: int,
    kv_quant: str,
    cpu_moe: int | str,
) -> tuple[int, int | None, int]:
    """Resolve ``(total_vram_bytes, resolved_cpu_moe, gpu_weight_bytes)`` for one GGUF trial.

    Reads ``allocation-mask.json`` emitted by :func:`quantize.gguf` and inspects the
    generated GGUF's :class:`GGUFInventory` so ``cpu_moe='auto'`` resolves to an exact
    offloaded layer count passed into :func:`judge_artifact` and GPU-resident weight bytes
    exclude CPU-offloaded MoE experts.
    """
    from actuator.actuators import dynamic_gguf

    gguf_file = Path(gguf_file)
    mask_doc = _read_allocation_mask_doc(export_dir)
    inventory = dynamic_gguf.read_gguf_inventory(gguf_file)
    file_bytes = gguf_file.stat().st_size if gguf_file.is_file() else 0
    kv_bytes = int(
        dynamic_gguf.estimate_kv_cache_bytes(
            inventory,
            context_length=context,
            kv_quant=kv_quant,
        )
    )
    reserve_bytes = int(
        dynamic_gguf.estimate_runtime_overhead_bytes(
            inventory,
            context_length=context,
        )
    )

    resolved_cpu_moe: int | None = None
    gpu_weight_bytes: int | None = None

    if mask_doc is not None:
        raw_layers = mask_doc.get("cpu_moe_layers")
        if isinstance(raw_layers, int) and not isinstance(raw_layers, bool) and raw_layers >= 0:
            resolved_cpu_moe = raw_layers
        raw_gpu = mask_doc.get("gpu_weight_bytes")
        if isinstance(raw_gpu, int) and not isinstance(raw_gpu, bool) and raw_gpu >= 0:
            gpu_weight_bytes = raw_gpu

    if resolved_cpu_moe is None or gpu_weight_bytes is None:
        layer_expert_bytes: dict[int, int] = {}
        for tensor in inventory.tensors:
            role = dynamic_gguf.classify_gguf_tensor(tensor.name, inventory.n_layers)
            if role.is_routed_expert and role.layer is not None:
                layer_expert_bytes[role.layer] = layer_expert_bytes.get(role.layer, 0) + int(
                    tensor.n_bytes
                )
        moe_layer_bytes = sorted(layer_expert_bytes.items())
        available_gpu = max(0, int(candidate_vram_bytes) - kv_bytes - reserve_bytes)
        offload_n, computed_gpu_bytes, _offload_bytes, _fits = dynamic_gguf._resolve_cpu_moe_offload(
            file_bytes,
            moe_layer_bytes,
            cpu_moe=cpu_moe,
            available_gpu_bytes=available_gpu,
            available_ram_bytes=None,
        )
        if resolved_cpu_moe is None:
            resolved_cpu_moe = int(offload_n)
        if gpu_weight_bytes is None:
            gpu_weight_bytes = int(computed_gpu_bytes)

    total_vram = int(gpu_weight_bytes + kv_bytes + reserve_bytes)
    if (
        mask_doc is not None
        and isinstance(mask_doc.get("estimated_total_vram_bytes"), int)
        and not isinstance(mask_doc.get("estimated_total_vram_bytes"), bool)
        and isinstance(mask_doc.get("gpu_weight_bytes"), int)
    ):
        total_vram = int(mask_doc["estimated_total_vram_bytes"])

    judge_cpu_moe = resolved_cpu_moe if (resolved_cpu_moe is not None and resolved_cpu_moe > 0) else None
    return total_vram, judge_cpu_moe, int(gpu_weight_bytes)


def _resolve_eval_data_path(model_str: str, eval_data: str | Path | None) -> str | None:
    """Resolve an explicit held-out eval path or auto-detect ``data/eval.jsonl`` from a run dir."""
    if eval_data is not None:
        return str(Path(eval_data).expanduser())
    candidate = Path(model_str).expanduser()
    for base in (candidate, candidate.parent):
        eval_split = base / "data" / "eval.jsonl"
        if eval_split.is_file():
            return str(eval_split)
    if (candidate / "receipt.json").is_file():
        try:
            from actuator.audit.receipt import read_receipt
            from actuator.eval import heldout

            dataset = read_receipt(candidate)["run"].get("dataset")
            found = heldout.unseen(dataset)
            if found is not None and isinstance(found[0], (str, Path)) and Path(found[0]).is_file():
                return str(Path(found[0]))
        except Exception:
            pass
    return None


def _evaluate_gguf_trial(
    *,
    trial_number: int,
    model_path: Path,
    trial_dir: Path,
    target_vram_scale: float,
    alloc_mode: str,
    kv_quant: str,
    cpu_moe: int | str,
    target_vram: str,
    target_vram_bytes: int,
    context: int,
    calibration_data: str | None,
    eval_data: str | None,
    max_kld: float | None,
) -> SearchTrialResult:
    from actuator.actuators import quantize
    from actuator.eval.quantized import judge_artifact

    del target_vram  # Budget is controlled explicitly via target_vram_bytes * target_vram_scale.
    export_dir = trial_dir / "gguf"
    eval_dir = trial_dir / "eval"
    candidate_vram_bytes = max(1, int(round(target_vram_bytes * float(target_vram_scale))))

    try:
        written = quantize.gguf(
            model_path,
            export_dir,
            target_vram=candidate_vram_bytes,
            alloc_mode=alloc_mode,
            context=context,
            kv_quant=kv_quant,
            cpu_moe=cpu_moe,
            calibration_data=calibration_data,
            calibration_mode="assistant-dense" if calibration_data else "full",
            no_judge=True,
        )
        gguf_path = Path(written[0][1].path)
        total_vram, resolved_cpu_moe, gpu_weight_bytes = _resolve_trial_vram_and_cpu_moe(
            gguf_path,
            export_dir,
            candidate_vram_bytes=candidate_vram_bytes,
            context=context,
            kv_quant=kv_quant,
            cpu_moe=cpu_moe,
        )
        doc = judge_artifact(
            gguf_path,
            reference_path=model_path,
            out_dir=eval_dir,
            runtime="gguf",
            data_file=eval_data,
            calibration_file=calibration_data,
            kv_quant=kv_quant,
            context=context,
            cpu_moe=resolved_cpu_moe,
        )
        metrics = _extract_eval_metrics(doc)
        kld = _finite_float(metrics["kld_mean"])
        tps = _finite_float(metrics["generated_tokens_per_second"])
        eos_ok = bool(metrics["eos_sanity_passed"])
        within_kld = (max_kld is None) or (kld is not None and kld <= max_kld)
        feasible = bool(
            kld is not None
            and tps is not None
            and eos_ok
            and total_vram <= target_vram_bytes
            and within_kld
        )
        return SearchTrialResult(
            trial_number=trial_number,
            target_vram_scale=float(target_vram_scale),
            alloc_mode=alloc_mode,
            kv_quant=kv_quant,
            cpu_moe=cpu_moe,
            kld_mean=kld,
            generated_tokens_per_second=tps,
            prompt_tokens_per_second=_finite_float(metrics["prompt_tokens_per_second"]),
            divergence_at_32=_finite_float(metrics["divergence_at_32"]),
            eos_sanity_passed=eos_ok,
            total_vram_bytes=total_vram,
            target_vram_bytes=target_vram_bytes,
            feasible=feasible,
            resolved_cpu_moe=resolved_cpu_moe if resolved_cpu_moe is not None else 0,
            gpu_weight_bytes=gpu_weight_bytes,
            artifact_dir=str(export_dir),
            error=None,
        )
    except Exception as exc:
        return SearchTrialResult(
            trial_number=trial_number,
            target_vram_scale=float(target_vram_scale),
            alloc_mode=alloc_mode,
            kv_quant=kv_quant,
            cpu_moe=cpu_moe,
            kld_mean=None,
            generated_tokens_per_second=None,
            prompt_tokens_per_second=None,
            divergence_at_32=None,
            eos_sanity_passed=False,
            total_vram_bytes=None,
            target_vram_bytes=target_vram_bytes,
            feasible=False,
            resolved_cpu_moe=None,
            gpu_weight_bytes=None,
            artifact_dir=None,
            error=str(exc),
        )


def search_quant_config(
    model: str | Path,
    *,
    target_vram: str | int,
    out: str | Path,
    context: int = 32768,
    data: str | Path | None = None,
    eval_data: str | Path | None = None,
    trials: int = 8,
    max_kld: float | None = None,
    kv_quants: Sequence[str] | None = None,
    seed: int = 42,
    export_anyway: bool = False,
    dry_run: bool = False,
    trial_evaluator: Callable[..., SearchTrialResult] | None = None,
) -> dict[str, Any]:
    """Run a multi-objective Optuna Pareto search over dynamic GGUF + KV + CPU-MoE configs."""
    from actuator.actuators import _calibration, dynamic_gguf, quantize
    from actuator.recipes import compat

    if isinstance(context, bool) or not isinstance(context, int) or context <= 0:
        raise ActuatorRefusal(
            f"--context must be a positive integer, got {context!r}. Nothing was written.",
            code="compat_conflict",
            facts={"context": context},
        )
    if isinstance(trials, bool) or not isinstance(trials, int) or trials <= 0:
        raise ActuatorRefusal(
            f"--trials must be a positive integer, got {trials!r}. Nothing was written.",
            code="compat_conflict",
            facts={"trials": trials},
        )
    if max_kld is not None:
        max_kld_f = _finite_float(max_kld)
        if max_kld_f is None or max_kld_f <= 0.0:
            raise ActuatorRefusal(
                f"--max-kld must be a finite positive float, got {max_kld!r}. Nothing was written.",
                code="compat_conflict",
                facts={"max_kld": str(max_kld)},
            )
        max_kld = max_kld_f

    if isinstance(target_vram, float) and not math.isfinite(target_vram):
        raise ActuatorRefusal(
            f"--target-vram must be finite and positive, got {target_vram!r}. Nothing was written.",
            code="compat_conflict",
            facts={"target_vram": str(target_vram)},
        )
    target_vram_str = str(target_vram)
    target_vram_bytes = int(dynamic_gguf.parse_vram_budget(target_vram))
    if target_vram_bytes <= 0:
        raise ActuatorRefusal(
            f"--target-vram must be positive, got {target_vram!r}. Nothing was written.",
            code="compat_conflict",
            facts={"target_vram": target_vram_str},
        )
    model_str = str(model)
    out_path = Path(out).expanduser()
    cal_str = str(data) if data is not None else None
    eval_str = _resolve_eval_data_path(model_str, eval_data)

    _calibration.assert_disjoint_files(cal_str, eval_str)

    traits = compat.inspect_model_traits(model_str, allow_hub=not dry_run)
    space = build_search_space(
        traits,
        has_calibration=cal_str is not None,
        kv_quants=kv_quants,
    )
    report = compat.validate_block(
        "compress-search",
        traits,
        options={
            "target_vram": target_vram_str,
            "context": context,
            "trials": trials,
            "kv_quants": space["kv_quants"],
        },
        calibration_data=cal_str,
        eval_data=eval_str,
        export_anyway=export_anyway,
    )
    report.raise_if_incompatible()

    optuna_installed = importlib.util.find_spec("optuna") is not None
    plan: dict[str, Any] = {
        "schema": SEARCH_SCHEMA,
        "dry_run": bool(dry_run),
        "model": model_str,
        "out": str(out_path),
        "target_vram": target_vram_str,
        "target_vram_bytes": target_vram_bytes,
        "context": context,
        "trials_requested": trials,
        "max_kld": float(max_kld) if max_kld is not None else None,
        "calibration_data": cal_str,
        "eval_data": eval_str,
        "search_space": space,
        "objectives": [
            {"name": "kld_mean", "direction": "minimize"},
            {"name": "generated_tokens_per_second", "direction": "maximize"},
        ],
        "constraints": ["total_vram_bytes <= target_vram_bytes", "eos_sanity_passed == true"],
        "optuna_installed": optuna_installed,
        "compatibility": report.as_dict(),
    }
    if dry_run:
        return plan

    if trial_evaluator is None:
        if eval_str is None:
            raise ActuatorRefusal(
                "actuator compress search requires held-out evaluation data (--eval-data FILE) "
                "or an Actuator run directory containing data/eval.jsonl. Nothing was written.",
                code="eval_data_missing",
                facts={"model": model_str},
                remedies=({"choose": "eval_data"},),
            )
        eval_file = Path(eval_str).expanduser()
        if not eval_file.is_file():
            raise ActuatorRefusal(
                f"--eval-data file not found or not readable: {eval_file}. Nothing was written.",
                code="eval_data_missing",
                facts={"eval_data": str(eval_file)},
                remedies=({"choose": "eval_data"},),
            )

    if out_path.exists() and (not out_path.is_dir() or any(out_path.iterdir())):
        raise ActuatorRefusal(
            f"--out {out_path} already exists and is not an empty directory; pass a new --out. "
            "Nothing was written.",
            code="refused",
            facts={"out": str(out_path)},
        )

    optuna = _require_optuna()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    model_path = (
        Path(model_str).expanduser()
        if trial_evaluator is not None
        else quantize.resolve_model_source(model_str, export_anyway=export_anyway)
    )
    out_path.mkdir(parents=True, exist_ok=True)
    trials_root = out_path / "trials"
    trials_root.mkdir(parents=True, exist_ok=True)

    evaluator = trial_evaluator or _evaluate_gguf_trial
    evaluated: list[dict[str, Any]] = []
    cache: dict[tuple[float, str, str, str], SearchTrialResult] = {}

    sampler = optuna.samplers.NSGAIISampler(seed=seed)
    study = optuna.create_study(
        directions=["minimize", "maximize"],
        sampler=sampler,
    )

    def _objective(trial: Any) -> tuple[float, float]:
        target_vram_scale = float(
            trial.suggest_categorical("target_vram_scale", space["target_vram_scales"])
        )
        alloc_mode = str(trial.suggest_categorical("alloc_mode", space["alloc_modes"]))
        kv_quant = str(trial.suggest_categorical("kv_quant", space["kv_quants"]))
        cpu_moe_val = trial.suggest_categorical("cpu_moe", space["cpu_moe"])
        cache_key = (target_vram_scale, alloc_mode, kv_quant, str(cpu_moe_val))

        if cache_key in cache:
            cached = cache[cache_key]
            res = SearchTrialResult(
                trial_number=trial.number,
                target_vram_scale=cached.target_vram_scale,
                alloc_mode=cached.alloc_mode,
                kv_quant=cached.kv_quant,
                cpu_moe=cached.cpu_moe,
                kld_mean=cached.kld_mean,
                generated_tokens_per_second=cached.generated_tokens_per_second,
                prompt_tokens_per_second=cached.prompt_tokens_per_second,
                divergence_at_32=cached.divergence_at_32,
                eos_sanity_passed=cached.eos_sanity_passed,
                total_vram_bytes=cached.total_vram_bytes,
                target_vram_bytes=cached.target_vram_bytes,
                feasible=cached.feasible,
                resolved_cpu_moe=cached.resolved_cpu_moe,
                gpu_weight_bytes=cached.gpu_weight_bytes,
                artifact_dir=cached.artifact_dir,
                error=cached.error,
            )
        else:
            trial_dir = trials_root / f"trial-{trial.number:02d}"
            trial_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"  trial {trial.number + 1}/{trials}: vram_scale={target_vram_scale:.2f} "
                f"alloc={alloc_mode} kv={kv_quant} cpu_moe={cpu_moe_val}",
                file=sys.stderr,
                flush=True,
            )
            res = evaluator(
                trial_number=trial.number,
                model_path=model_path,
                trial_dir=trial_dir,
                target_vram_scale=target_vram_scale,
                alloc_mode=alloc_mode,
                kv_quant=kv_quant,
                cpu_moe=cpu_moe_val,
                target_vram=target_vram_str,
                target_vram_bytes=target_vram_bytes,
                context=context,
                calibration_data=cal_str,
                eval_data=eval_str,
                max_kld=max_kld,
            )
            cache[cache_key] = res

        kld_val = _finite_float(res.kld_mean)
        tps_val = _finite_float(res.generated_tokens_per_second)
        if (res.kld_mean is not None and kld_val is None) or (
            res.generated_tokens_per_second is not None and tps_val is None
        ):
            res = SearchTrialResult(
                trial_number=res.trial_number,
                target_vram_scale=res.target_vram_scale,
                alloc_mode=res.alloc_mode,
                kv_quant=res.kv_quant,
                cpu_moe=res.cpu_moe,
                kld_mean=kld_val,
                generated_tokens_per_second=tps_val,
                prompt_tokens_per_second=_finite_float(res.prompt_tokens_per_second),
                divergence_at_32=_finite_float(res.divergence_at_32),
                eos_sanity_passed=res.eos_sanity_passed,
                total_vram_bytes=res.total_vram_bytes,
                target_vram_bytes=res.target_vram_bytes,
                feasible=False,
                resolved_cpu_moe=res.resolved_cpu_moe,
                gpu_weight_bytes=res.gpu_weight_bytes,
                artifact_dir=res.artifact_dir,
                error=res.error or "Trial produced non-finite objective values.",
            )

        evaluated.append(res.as_dict())
        vram_violation = (
            float(res.total_vram_bytes - target_vram_bytes) / float(max(target_vram_bytes, 1))
            if res.total_vram_bytes is not None
            else 1.0
        )
        if not math.isfinite(vram_violation):
            vram_violation = 1.0
        sanity_violation = 0.0 if res.eos_sanity_passed else 1.0
        set_constraint = getattr(trial, "set_constraint", None)
        if callable(set_constraint):
            set_constraint("vram", vram_violation)
            set_constraint("eos_sanity", sanity_violation)
        trial.set_user_attr("constraints", [vram_violation, sanity_violation])
        obj_kld = kld_val if kld_val is not None else 1e6
        obj_tps = tps_val if tps_val is not None else 0.0
        return obj_kld, obj_tps

    study.optimize(_objective, n_trials=trials)

    pareto = compute_pareto_frontier(evaluated)
    best = select_best_trial(pareto)

    winning_artifact: str | None = None
    best_dir = out_path / "best"
    if best is not None and best.get("artifact_dir"):
        src_dir = Path(str(best["artifact_dir"]))
        if src_dir.is_dir():
            best_dir.mkdir(parents=True, exist_ok=True)
            for item in sorted(src_dir.iterdir()):
                if item.is_file():
                    shutil.copy2(item, best_dir / item.name)
            eval_src = src_dir.parent / "eval" / "quantized.json"
            if eval_src.is_file():
                shutil.copy2(eval_src, best_dir / "quantized.json")
            gguf_files = sorted(best_dir.glob("*.gguf"))
            winning_artifact = str(gguf_files[0].resolve()) if gguf_files else str(best_dir.resolve())

    receipt: dict[str, Any] = {
        "schema": SEARCH_SCHEMA,
        "dry_run": False,
        "created_at": datetime.now(UTC).isoformat(),
        "model": str(model_path),
        "out": str(out_path.resolve()),
        "target_vram": target_vram_str,
        "target_vram_bytes": target_vram_bytes,
        "context": context,
        "trials_requested": trials,
        "trials_completed": len(evaluated),
        "max_kld": float(max_kld) if max_kld is not None else None,
        "calibration_data": cal_str,
        "eval_data": eval_str,
        "search_space": space,
        "trials": evaluated,
        "pareto_frontier": pareto,
        "best_trial": best,
        "winning_artifact": winning_artifact,
        "receipt_path": str((out_path / SEARCH_RECEIPT_FILE).resolve()),
    }
    write_with_digest(
        out_path / SEARCH_RECEIPT_FILE,
        (json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"),
    )
    return receipt
