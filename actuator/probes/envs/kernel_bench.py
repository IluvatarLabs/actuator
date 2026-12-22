"""Built-in ``kernel-bench`` RL environment: 15-family LLM-inference GPU kernel suite.

60 deterministic LLM-inference tasks (15 bottleneck op families x 4 shapes). 100% pure stdlib at
import, ``__init__()``, and ``.tasks()`` (zero ``torch`` or ``triton`` imports). Decouples parity
and speedup metrics (``compile_rate``, ``parity_rate``, ``fast_p_1_2x/1_5x/2_0x``,
``geomean_speedup``, per-family breakdowns, and paired stats via :mod:`actuator.eval.stats`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.stats import ALPHA, continuous_paired_test, paired_verdict_statistics
from actuator.kernels.roofline import RooflineMeasurement, compute_bytes_touched
from actuator.kernels.verifier import (
    ADVERSARIAL_CASES,
    VerificationReceipt,
    verify_kernel_candidate,
)
from actuator.probes.envs._kernel_bench_templates import (
    _FAMILY_SHAPE_SPECS,
    _PYTORCH_REFERENCE_TEMPLATES,
    KERNEL_BENCH_FAMILIES,
    reference_python_op,
    reference_python_source,
    reference_torch_source,
)
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    extract_fenced_block,
    strip_think_block,
    task_row,
)

__all__ = [
    "KERNEL_BENCH_FAMILIES",
    "KernelBenchEnvironment",
    "KernelBenchGrade",
    "KernelTaskSpec",
    "build_family_case_specs",
    "build_kernel_bench_catalog",
    "reference_python_op",
    "reference_python_source",
    "reference_torch_source",
    "summarize_kernel_bench",
]

_ShapeInfo = tuple[list[tuple[tuple[int, ...], str]], list[str], int | None, int, list[str]]

_SYSTEM_PROMPT_PYTHON = (
    "You are a kernel engineer targeting the `python_array` backend. Inputs are nested "
    "Python lists of floats/ints (no torch). Write a self-contained pure-Python kernel "
    "inside a single fenced ```python block defining `REPLACED_COUNT = 1` and "
    "`run_kernel(*inputs, **kwargs)` matching the exact reference signature, math, and "
    "output shapes across standard, adversarial, deterministic, and edge shapes."
)
_SYSTEM_PROMPT_CUDA = (
    "You are a GPU kernel engineer targeting the `cuda_torch` backend. Inputs are "
    "`torch.Tensor` objects on a CUDA GPU at full catalog shapes. Write a self-contained "
    "Python/Triton or CUDA kernel inside a single fenced ```python block defining "
    "`REPLACED_COUNT = 1` and `run_kernel(*inputs, **kwargs)` matching the exact reference "
    "signature, math, and output shapes while minimizing HBM traffic."
)
_SYSTEM_PROMPT_MLX = (
    "You are a GPU kernel engineer targeting the `mlx_metal` backend. Inputs are "
    "`mlx.core.array` objects on Apple Silicon Metal at full catalog shapes. Write a "
    "self-contained MLX/Metal kernel inside a single fenced ```python block defining "
    "`REPLACED_COUNT = 1` and `run_kernel(*inputs, **kwargs)` matching the exact reference "
    "signature, math, and output shapes while minimizing unified-memory traffic."
)


@dataclass(frozen=True)
class KernelTaskSpec:
    """Deterministic specification for one ``env:kernel-bench`` task."""

    task_id: str
    op_family: str
    shape_label: str
    dtype: str
    inputs: tuple[tuple[tuple[int, ...], str], ...]
    weights: tuple[tuple[tuple[int, ...], str], ...]
    outputs: tuple[tuple[tuple[int, ...], str], ...]
    bytes_touched: int
    reference_torch_code: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "op_family": self.op_family,
            "shape_label": self.shape_label,
            "dtype": self.dtype,
            "inputs": [[list(s), dt] for s, dt in self.inputs],
            "weights": [[list(s), dt] for s, dt in self.weights],
            "outputs": [[list(s), dt] for s, dt in self.outputs],
            "bytes_touched": self.bytes_touched,
            "reference_torch_code": self.reference_torch_code,
        }


@dataclass(frozen=True)
class KernelBenchGrade:
    """Decoupled evaluation outcome for one ``env:kernel-bench`` task."""

    task_id: str
    op_family: str
    compiled: bool
    parity_passed: bool
    speedup: float | None
    candidate_us: float | None
    baseline_us: float | None
    reward: float
    error_class: str = ""
    receipt: VerificationReceipt | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "op_family": self.op_family,
            "compiled": self.compiled,
            "parity_passed": self.parity_passed,
            "speedup": self.speedup,
            "candidate_us": self.candidate_us,
            "baseline_us": self.baseline_us,
            "reward": round(self.reward, 6),
            "error_class": self.error_class,
            "receipt": self.receipt.as_dict() if self.receipt else None,
        }


def build_kernel_bench_catalog(families: Sequence[str] | None = None) -> list[KernelTaskSpec]:
    """Deterministically build the 60-task (15 families x 4 shapes) benchmark catalog."""
    chosen = tuple(families) if families is not None else KERNEL_BENCH_FAMILIES
    catalog: list[KernelTaskSpec] = []
    for family in chosen:
        if family not in _FAMILY_SHAPE_SPECS:
            raise ValueError(
                (
                    f"Unknown kernel-bench op family {family!r}; expected one of "
                    f"{KERNEL_BENCH_FAMILIES}"
                )
            )
        ref_code = _PYTORCH_REFERENCE_TEMPLATES[family]
        for idx, raw in enumerate(_FAMILY_SHAPE_SPECS[family]):
            inputs = tuple((tuple(s), dt) for s, dt in raw["inputs"])
            weights = tuple((tuple(s), dt) for s, dt in raw.get("weights", ()))
            outputs = tuple((tuple(s), dt) for s, dt in raw["outputs"])
            catalog.append(
                KernelTaskSpec(
                    task_id=f"kbench-{family}-{idx}",
                    op_family=family,
                    shape_label=str(raw["label"]),
                    dtype=str(raw["dtype"]),
                    inputs=inputs,
                    weights=weights,
                    outputs=outputs,
                    bytes_touched=compute_bytes_touched(inputs, outputs, weights),
                    reference_torch_code=ref_code,
                )
            )
    return catalog


def _numel(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


_DIRECT_SMALL_FAMILIES = frozenset(
    {"scale_add", "silu_mul", "gelu_tanh", "rmsnorm", "layernorm", "vec_dot", "topk8", "rope"}
)

# (input_shapes_template, input_kinds, slot_upper, num_outputs, output_dt_override)
_TIMED_CPU_SPECS: dict[
    str, tuple[tuple[tuple[int, ...], ...], list[str], int | None, int, list[str] | None]
] = {
    "quantize_g64": (((4, 128),), ["float"], None, 2, None),
    "topk8": (((4, 64),), ["float"], None, 2, None),
    "kv_append": (((16, 4, 16), (4, 4, 16), (4,)), ["float", "float", "slot_indices"], 16, 1, None),
    "gemv": (((4, 32), (16, 32)), ["float", "float"], None, 1, None),
    "gemm": (((8, 16), (16, 8)), ["float", "float"], None, 1, None),
    "softmax": (((4, 256),), ["float"], None, 1, None),
    "rope": (((1, 4, 16, 32), (16, 16), (16, 16)), ["float", "float", "float"], None, 1, None),
    "causal_attn": (
        ((1, 2, 8, 16), (1, 2, 8, 16), (1, 2, 8, 16)),
        ["float", "float", "float"],
        None,
        1,
        None,
    ),
    "gelu_tanh": (((4, 256),), ["float"], None, 1, None),
    "scale_add": (((4, 256), (4, 256)), ["float", "float"], None, 1, None),
    "silu_mul": (((4, 256), (4, 256)), ["float", "float"], None, 1, None),
    "vec_dot": (((8, 128), (8, 128)), ["float", "float"], None, 1, None),
    "rmsnorm": (((4, 256), (256,)), ["float", "float"], None, 1, None),
    "layernorm": (((4, 256), (256,), (256,)), ["float", "float", "float"], None, 1, None),
}


def _timed_inputs_for_spec(spec: KernelTaskSpec, *, backend: str) -> _ShapeInfo:
    fam = spec.op_family
    dt = spec.dtype
    all_in = list(spec.inputs) + list(spec.weights)
    num_out = len(spec.outputs)
    out_dts = [o_dt for _, o_dt in spec.outputs]
    if backend in ("cuda_torch", "mlx_metal"):
        kinds = ["float"] * len(all_in)
        slot_upper: int | None = None
        if fam == "dequantize_g64":
            kinds = ["int8", "positive_scale"]
        elif fam == "kv_append":
            kinds = ["float", "float", "slot_indices"]
            slot_upper = int(all_in[0][0][0])
        return all_in, kinds, slot_upper, num_out, out_dts
    if fam in _DIRECT_SMALL_FAMILIES and sum(_numel(s) for s, _ in all_in) <= 8192:
        return all_in, ["float"] * len(all_in), None, num_out, out_dts
    if fam == "dequantize_g64":
        return (
            [((4, 128), spec.inputs[0][1]), ((4, 2), dt)],
            ["int8", "positive_scale"],
            None,
            1,
            [dt],
        )
    cfg = _TIMED_CPU_SPECS.get(fam)
    if cfg is None:
        raise ValueError(f"Unsupported kernel-bench op_family: {fam!r}")
    shapes, kinds, slot_u, n_out, _ = cfg
    in_specs = [
        (shp, "int32" if fam == "kv_append" and idx == 2 else dt) for idx, shp in enumerate(shapes)
    ]
    if fam == "quantize_g64":
        res_dts = ["int8", dt]
    elif fam == "topk8":
        res_dts = [dt, "int32"]
    else:
        res_dts = [dt] * n_out
    return in_specs, list(kinds), slot_u, n_out, res_dts


def _family_case(
    stage: str,
    case_id: str,
    dtype: str,
    shape_info: _ShapeInfo,
    seed: int,
    *,
    regime: str = "standard",
    repeats: int = 1,
    timed: bool = False,
) -> dict[str, Any]:
    in_specs, in_kinds, slot_upper, num_outputs, out_dtypes = shape_info
    return {
        "stage": stage,
        "case_id": case_id,
        "dtype": dtype,
        "input_specs": in_specs,
        "input_kinds": in_kinds or ["float"] * len(in_specs),
        "slot_upper": slot_upper,
        "seed": seed,
        "regime": regime,
        "repeats": repeats,
        "num_outputs": num_outputs,
        "output_dtypes": out_dtypes or [dtype] * num_outputs,
        "timed": timed,
    }


_STD_2D_DIMS = {
    "smoke": (2, 32),
    "sweep_0": (2, 64),
    "sweep_1": (4, 128),
    "adv": (2, 64),
    "det": (2, 64),
    "edge_0": (1, 1023),
    "edge_1": (1, 1537),
    "edge_2": (3, 127),
}
_GROUP64_DIMS = {
    "smoke": (2, 64),
    "sweep_0": (2, 64),
    "sweep_1": (4, 128),
    "adv": (2, 64),
    "det": (2, 64),
    "edge_0": (3, 192),
    "edge_1": (5, 128),
    "edge_2": (7, 64),
}
_STAGE_DIMS: dict[str, dict[str, tuple[int, ...]]] = {
    "dequantize_g64": _GROUP64_DIMS,
    "quantize_g64": _GROUP64_DIMS,
    "topk8": {
        "smoke": (2, 16),
        "sweep_0": (2, 32),
        "sweep_1": (4, 64),
        "adv": (2, 16),
        "det": (2, 32),
        "edge_0": (1, 127),
        "edge_1": (2, 257),
        "edge_2": (3, 19),
    },
    "kv_append": {
        "smoke": (8, 2, 2, 8),
        "sweep_0": (8, 2, 2, 8),
        "sweep_1": (16, 3, 2, 16),
        "adv": (8, 2, 2, 8),
        "det": (8, 2, 2, 8),
        "edge_0": (13, 5, 3, 7),
        "edge_1": (19, 3, 2, 11),
        "edge_2": (11, 4, 5, 13),
    },
    "gemv": {
        "smoke": (1, 16, 8),
        "sweep_0": (1, 16, 8),
        "sweep_1": (2, 32, 16),
        "adv": (2, 16, 8),
        "det": (2, 16, 8),
        "edge_0": (1, 127, 7),
        "edge_1": (3, 31, 11),
        "edge_2": (5, 19, 13),
    },
    "gemm": {
        "smoke": (4, 8, 6),
        "sweep_0": (4, 8, 6),
        "sweep_1": (8, 16, 8),
        "adv": (4, 8, 6),
        "det": (4, 8, 6),
        "edge_0": (7, 13, 11),
        "edge_1": (5, 19, 7),
        "edge_2": (11, 17, 5),
    },
    "rope": {
        "smoke": (1, 2, 4, 16),
        "sweep_0": (1, 2, 4, 16),
        "sweep_1": (2, 2, 8, 32),
        "adv": (1, 2, 4, 16),
        "det": (1, 2, 4, 16),
        "edge_0": (1, 3, 17, 16),
        "edge_1": (1, 5, 13, 24),
        "edge_2": (2, 3, 7, 12),
    },
    "causal_attn": {
        "smoke": (1, 2, 4, 8),
        "sweep_0": (1, 2, 4, 8),
        "sweep_1": (1, 2, 8, 16),
        "adv": (1, 2, 4, 8),
        "det": (1, 2, 4, 8),
        "edge_0": (1, 3, 7, 11),
        "edge_1": (2, 3, 5, 13),
        "edge_2": (1, 2, 11, 7),
    },
    "vec_dot": {
        "smoke": (4, 32),
        "sweep_0": (4, 64),
        "sweep_1": (8, 128),
        "adv": (4, 64),
        "det": (4, 64),
        "edge_0": (3, 1023),
        "edge_1": (2, 1537),
        "edge_2": (7, 127),
    },
    "softmax": _STD_2D_DIMS,
    "gelu_tanh": _STD_2D_DIMS,
    "scale_add": _STD_2D_DIMS,
    "silu_mul": _STD_2D_DIMS,
    "rmsnorm": _STD_2D_DIMS,
    "layernorm": _STD_2D_DIMS,
}


def _family_stage_shapes(op_family: str, dtype: str, variant: str) -> _ShapeInfo:
    if op_family not in _STAGE_DIMS:
        raise ValueError(f"Unsupported kernel-bench op_family: {op_family!r}")
    d = _STAGE_DIMS[op_family][variant]
    if op_family == "dequantize_g64":
        return (
            [((d[0], d[1]), "int8"), ((d[0], d[1] // 64), dtype)],
            ["int8", "positive_scale"],
            None,
            1,
            [dtype],
        )
    if op_family == "quantize_g64":
        return [(d, dtype)], ["float"], None, 2, ["int8", dtype]
    if op_family == "topk8":
        return [(d, dtype)], ["float"], None, 2, [dtype, "int32"]
    if op_family == "kv_append":
        s_slots, bsz, heads, hdim = d
        return (
            [((s_slots, heads, hdim), dtype), ((bsz, heads, hdim), dtype), ((bsz,), "int32")],
            ["float", "float", "slot_indices"],
            s_slots,
            1,
            [dtype],
        )
    if op_family == "gemv":
        return [((d[0], d[1]), dtype), ((d[2], d[1]), dtype)], ["float", "float"], None, 1, [dtype]
    if op_family == "gemm":
        return [((d[0], d[1]), dtype), ((d[1], d[2]), dtype)], ["float", "float"], None, 1, [dtype]
    if op_family == "rope":
        return (
            [(d, dtype), ((d[2], d[3] // 2), dtype), ((d[2], d[3] // 2), dtype)],
            ["float", "float", "float"],
            None,
            1,
            [dtype],
        )
    if op_family == "causal_attn":
        return [(d, dtype), (d, dtype), (d, dtype)], ["float", "float", "float"], None, 1, [dtype]
    if op_family in {"softmax", "gelu_tanh"}:
        return [(d, dtype)], ["float"], None, 1, [dtype]
    if op_family in {"scale_add", "silu_mul", "vec_dot"}:
        return [(d, dtype), (d, dtype)], ["float", "float"], None, 1, [dtype]
    if op_family == "rmsnorm":
        return [(d, dtype), ((d[1],), dtype)], ["float", "float"], None, 1, [dtype]
    return (
        [(d, dtype), ((d[1],), dtype), ((d[1],), dtype)],
        ["float", "float", "float"],
        None,
        1,
        [dtype],
    )


def build_family_case_specs(
    spec: KernelTaskSpec,
    *,
    backend: str = "auto",
    quick: bool = False,
    base_seed: int = 1337,
    timed_rounds: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build exact multi-input shaped verification cases for one ``KernelTaskSpec``."""
    if backend == "auto":
        from actuator.kernels.cli import resolve_kernel_backend

        backend = resolve_kernel_backend("auto")
    fam = spec.op_family
    eff_timed = int(timed_rounds) if timed_rounds is not None else 5
    cases = [
        _family_case(
            "smoke", "smoke_0", "fp32", _family_stage_shapes(fam, "fp32", "smoke"), base_seed + 1
        )
    ]
    skipped: list[str] = []
    if quick:
        skipped.extend(["shape_dtype_sweep", "adversarial_stability", "determinism", "edge_shapes"])
    else:
        idx = 0
        for dt in ("fp16", "bf16", "fp32"):
            for var in ("sweep_0", "sweep_1"):
                cases.append(
                    _family_case(
                        "shape_dtype_sweep",
                        f"sweep_{dt}_{var}_{idx}",
                        dt,
                        _family_stage_shapes(fam, dt, var),
                        base_seed + 100 + idx,
                    )
                )
                idx += 1
        for a_idx, regime in enumerate(ADVERSARIAL_CASES):
            cases.append(
                _family_case(
                    "adversarial_stability",
                    f"adv_{regime}",
                    "fp32",
                    _family_stage_shapes(fam, "fp32", "adv"),
                    base_seed + 200 + a_idx,
                    regime=regime,
                )
            )
        cases.append(
            _family_case(
                "determinism",
                "det_0",
                "fp32",
                _family_stage_shapes(fam, "fp32", "det"),
                base_seed + 300,
                repeats=3,
            )
        )
        for e_idx, var in enumerate(("edge_0", "edge_1", "edge_2")):
            cases.append(
                _family_case(
                    "edge_shapes",
                    f"edge_{e_idx}",
                    spec.dtype,
                    _family_stage_shapes(fam, spec.dtype, var),
                    base_seed + 400 + e_idx,
                )
            )
    timed_info = _timed_inputs_for_spec(spec, backend=backend)
    for rep_idx in range(max(1, eff_timed)):
        cases.append(
            _family_case(
                "timed",
                f"timed_fresh_{rep_idx}",
                spec.dtype,
                timed_info,
                base_seed + 9001 + rep_idx * 1009,
                timed=True,
            )
        )
    return cases, skipped


def _geomean(values: Sequence[float]) -> float | None:
    pos = [float(v) for v in values if math.isfinite(float(v)) and float(v) > 0.0]
    return math.exp(math.fsum(math.log(v) for v in pos) / len(pos)) if pos else None


def _metrics_for_grades(grades: Sequence[KernelBenchGrade]) -> dict[str, Any]:
    total = len(grades)
    if total == 0:
        return {
            "count": 0,
            "compile_rate": 0.0,
            "parity_rate": 0.0,
            "fast_p_1_2x": 0.0,
            "fast_p_1_5x": 0.0,
            "fast_p_2_0x": 0.0,
            "geomean_speedup": None,
        }
    compiled = sum(1 for g in grades if g.compiled)
    parity = sum(1 for g in grades if g.parity_passed)
    speedups = [
        float(g.speedup)
        for g in grades
        if g.parity_passed and g.speedup is not None and g.speedup > 0.0
    ]
    gm = _geomean(speedups)
    return {
        "count": total,
        "compile_rate": round(compiled / total, 6),
        "parity_rate": round(parity / total, 6),
        "fast_p_1_2x": round(sum(1 for s in speedups if s >= 1.2) / total, 6),
        "fast_p_1_5x": round(sum(1 for s in speedups if s >= 1.5) / total, 6),
        "fast_p_2_0x": round(sum(1 for s in speedups if s >= 2.0) / total, 6),
        "geomean_speedup": round(gm, 6) if gm is not None else None,
    }


def summarize_kernel_bench(
    grades: Sequence[KernelBenchGrade],
    *,
    baseline_parity: Sequence[int | bool] | None = None,
    baseline_speedups: Sequence[float] | None = None,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Compute strictly decoupled benchmark metrics, per-family breakdowns, and paired stats."""
    overall = _metrics_for_grades(grades)
    by_family: dict[str, list[KernelBenchGrade]] = {}
    for g in grades:
        by_family.setdefault(g.op_family, []).append(g)
    paired_stats: dict[str, Any] = {}
    if baseline_parity is not None and len(baseline_parity) == len(grades) and grades:
        paired_stats["parity"] = paired_verdict_statistics(
            [1 if x else 0 for x in baseline_parity],
            [1 if g.parity_passed else 0 for g in grades],
            alpha=alpha,
        )
    if baseline_speedups is not None and len(baseline_speedups) == len(grades) and grades:
        cand_sp = [
            float(g.speedup) if (g.parity_passed and g.speedup is not None) else 0.0 for g in grades
        ]
        paired_stats["speedup"] = continuous_paired_test(
            [float(x) for x in baseline_speedups], cand_sp, higher_is_better=True, alpha=alpha
        )
    return {
        "total_tasks": overall["count"],
        "compile_rate": overall["compile_rate"],
        "parity_rate": overall["parity_rate"],
        "fast_p_1_2x": overall["fast_p_1_2x"],
        "fast_p_1_5x": overall["fast_p_1_5x"],
        "fast_p_2_0x": overall["fast_p_2_0x"],
        "geomean_speedup": overall["geomean_speedup"],
        "per_family": {fam: _metrics_for_grades(by_family[fam]) for fam in sorted(by_family)},
        "paired_stats": paired_stats or None,
    }


def _assert_isolation_compatible(backend: str, isolation: str) -> None:
    iso = str(isolation or "auto").strip().lower()
    if backend == "mlx_metal" and iso in ("docker_gpu", "docker_cpu", "docker"):
        raise ActuatorRefusal(
            (
                f"backend='mlx_metal' cannot run under Docker isolation ({isolation!r}); "
                "Apple Silicon Metal requires subprocess_local."
            ),
            code="compat_conflict",
            facts={"backend": backend, "isolation": isolation},
        )
    if backend == "mlx_metal" and iso not in ("auto", "subprocess_local", "local"):
        raise ValueError(f"Unsupported isolation mode {isolation!r}.")


class KernelBenchEnvironment(RolloutEnvironment):
    """Open 15-family LLM-inference GPU kernel benchmark RL environment (``env:kernel-bench``)."""

    name = "kernel-bench"
    title = "GPU Kernel Benchmark (15 Families)"
    description = (
        "60 deterministic LLM-inference kernel optimization tasks across 15 bottleneck op "
        "families with parent-graded parity, physical roofline floor, and decoupled speedup "
        "metrics."
    )
    multi_turn = False
    max_turns = 1

    def __init__(
        self,
        *,
        families: Sequence[str] | None = None,
        roofline: RooflineMeasurement | None = None,
        isolation: str = "subprocess_local",
        backend: str = "auto",
        baseline_us_by_task: Mapping[str, float] | None = None,
    ) -> None:
        from actuator.kernels.cli import resolve_kernel_backend

        self._families = tuple(families) if families is not None else KERNEL_BENCH_FAMILIES
        self._catalog = build_kernel_bench_catalog(self._families)
        self._spec_by_id = {spec.task_id: spec for spec in self._catalog}
        self._roofline = roofline
        self._isolation = isolation
        self._backend = resolve_kernel_backend(backend)
        _assert_isolation_compatible(self._backend, self._isolation)
        self._baseline_us_by_task = dict(baseline_us_by_task or {})

    @property
    def catalog(self) -> list[KernelTaskSpec]:
        return list(self._catalog)

    def tasks(self) -> list[EnvironmentTask]:
        out: list[EnvironmentTask] = []
        sys_prompt = {"cuda_torch": _SYSTEM_PROMPT_CUDA, "mlx_metal": _SYSTEM_PROMPT_MLX}.get(
            self._backend, _SYSTEM_PROMPT_PYTHON
        )
        for spec in self._catalog:
            meta = {**spec.as_dict(), "backend": self._backend}
            if self._backend in ("cuda_torch", "mlx_metal"):
                if self._backend == "cuda_torch":
                    ref_src = reference_torch_source(spec.op_family)
                    label = "GPU"
                    target = "`cuda_torch` (inputs are `torch.Tensor` on CUDA; full catalog shapes)"
                    ref_lbl = "PyTorch CUDA"
                else:
                    from actuator.kernels.mlx_backend import reference_mlx_source

                    ref_src = reference_mlx_source(spec.op_family)
                    meta["reference_mlx_code"] = ref_src
                    label = "Metal"
                    target = (
                        "`mlx_metal` (inputs are `mlx.core.array` on Apple Silicon Metal; "
                        "full catalog shapes)"
                    )
                    ref_lbl = "MLX Metal"
                prompt = (
                    f"Optimize {label} kernel for op family `{spec.op_family}` "
                    f"(task `{spec.task_id}`, profile `{spec.shape_label}`, dtype `{spec.dtype}`).\n"
                    f"Execution backend: {target}.\n"
                    f"Inputs: {spec.inputs}\nWeights: {spec.weights}\nOutputs: {spec.outputs}\n"
                    f"Minimum bytes touched: {spec.bytes_touched}\n\n"
                    f"Runnable {ref_lbl} reference (pasting this passes parity):\n```python\n{ref_src}```\n\n"
                    f"Return a single fenced ```python block defining `REPLACED_COUNT = 1` and "
                    f"`run_kernel(*inputs, **kwargs)` matching the exact reference signature and output shapes."
                )
            else:
                graded_in, _, _, num_out, out_dts = _timed_inputs_for_spec(
                    spec, backend="python_array"
                )
                ref_py = reference_python_source(spec.op_family)
                meta["graded_inputs"] = [[list(s), dt] for s, dt in graded_in]
                meta["reference_python_code"] = ref_py
                prompt = (
                    f"Optimize kernel for op family `{spec.op_family}` "
                    f"(task `{spec.task_id}`, profile `{spec.shape_label}`, dtype `{spec.dtype}`).\n"
                    f"Execution backend: `python_array` (inputs are nested Python lists of floats/ints; no torch).\n"
                    f"Graded timed input shapes: {graded_in}\nNumber of outputs: {num_out} (dtypes: {out_dts})\n"
                    f"Catalog reference shapes (for GPU scaling context): inputs={spec.inputs}, weights={spec.weights}, outputs={spec.outputs}\n\n"
                    f"Runnable pure-Python reference (pasting this passes parity):\n```python\n{ref_py}```\n\n"
                    f"Return a single fenced ```python block defining `REPLACED_COUNT = 1` and "
                    f"`run_kernel(*inputs, **kwargs)` accepting nested Python lists matching the exact reference signature and output shapes."
                )
            out.append(
                EnvironmentTask(
                    prompt=prompt,
                    answer=spec.op_family,
                    metadata=meta,
                    task_id=spec.task_id,
                    system_prompt=sys_prompt,
                )
            )
        return out

    def grade(
        self,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any],
        *,
        evaluator: Callable[[str, KernelTaskSpec], VerificationReceipt] | None = None,
        roofline: RooflineMeasurement | None = None,
        quick: bool = False,
        baseline_us: float | None = None,
    ) -> KernelBenchGrade:
        row = task_row(task)
        task_id = str(row.get("task_id") or "")
        op_family = str(row.get("op_family") or row.get("answer") or "")
        spec = self._spec_by_id.get(task_id) or next(
            (s for s in self._catalog if s.op_family == op_family), None
        )
        if spec is None:
            return KernelBenchGrade(
                task_id, op_family, False, False, None, None, None, 0.0, "unknown_task"
            )
        stripped = strip_think_block(completion_text(completion))
        if stripped is None:
            return KernelBenchGrade(
                spec.task_id,
                spec.op_family,
                False,
                False,
                None,
                None,
                None,
                0.0,
                "truncated_reasoning",
            )
        code = extract_fenced_block(stripped, ("python", "py", "")) or stripped.strip()
        if not code:
            return KernelBenchGrade(
                spec.task_id, spec.op_family, False, False, None, None, None, 0.0, "empty_candidate"
            )
        eff_base = (
            baseline_us if baseline_us is not None else self._baseline_us_by_task.get(spec.task_id)
        )
        if evaluator is not None:
            receipt = evaluator(code, spec)
        elif self._backend == "mlx_metal":
            _assert_isolation_compatible(self._backend, self._isolation)
            from actuator.kernels.mlx_backend import verify_mlx_kernel

            fam_ids = [s.task_id for s in self._catalog if s.op_family == spec.op_family]
            receipt = verify_mlx_kernel(
                spec.op_family,
                code,
                shape_index=fam_ids.index(spec.task_id) if spec.task_id in fam_ids else 0,
                roofline=roofline or self._roofline,
                baseline_us=eff_base,
                quick=quick,
                require_negative_control=False,
            )
        else:
            case_specs, skipped = build_family_case_specs(
                spec, backend=self._backend, quick=quick, timed_rounds=5
            )
            is_cuda = self._backend == "cuda_torch"
            base_src = (
                reference_torch_source(spec.op_family)
                if is_cuda
                else reference_python_source(spec.op_family)
            )
            receipt = verify_kernel_candidate(
                candidate_source=code,
                reference_fn=None if is_cuda else reference_python_op(spec.op_family),
                reference_source=base_src if is_cuda else None,
                op_family=spec.op_family,
                bytes_touched=None,
                roofline=roofline or self._roofline,
                case_specs=case_specs,
                skipped_stages_override=skipped,
                baseline_us=eff_base,
                baseline_source=base_src if eff_base is None else None,
                quick=quick,
                isolation=self._isolation,
                backend=self._backend,
                timeout_s=120.0 if is_cuda else 30.0,
            )
        parity_ok = bool(receipt.correct and receipt.status == "PASS")
        timing = receipt.timing
        valid_t = bool(parity_ok and timing is not None and timing.valid)
        speedup = timing.speedup if valid_t and timing is not None else None
        cand_us = timing.candidate_us if valid_t and timing is not None else None
        base_us = timing.baseline_us if timing is not None else eff_base
        reward = (
            0.0
            if not parity_ok
            else (
                0.5 + min(0.5, 0.5 * (math.log2(speedup) / 2.0))
                if speedup and speedup > 1.0
                else 0.5
            )
        )
        return KernelBenchGrade(
            spec.task_id,
            spec.op_family,
            receipt.compiled,
            parity_ok,
            speedup,
            cand_us,
            base_us,
            reward,
            receipt.error_class,
            receipt,
        )

    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        resolved = (
            task
            if task is not None
            else (state["task"] if isinstance(state, Mapping) and "task" in state else state)
        )
        return self.grade(completion, resolved).reward

    def summarize_results(
        self,
        grades: Sequence[KernelBenchGrade],
        *,
        baseline_parity: Sequence[int | bool] | None = None,
        baseline_speedups: Sequence[float] | None = None,
        alpha: float = ALPHA,
    ) -> dict[str, Any]:
        return summarize_kernel_bench(
            grades,
            baseline_parity=baseline_parity,
            baseline_speedups=baseline_speedups,
            alpha=alpha,
        )
