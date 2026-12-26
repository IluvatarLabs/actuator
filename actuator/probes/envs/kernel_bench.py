"""``env:kernel-bench``: 60 GPU kernel tasks, 15 LLM-inference op families at four shapes each."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.kernels.cli import resolve_kernel_backend
from actuator.kernels.roofline import compute_bytes_touched
from actuator.kernels.verifier import ADVERSARIAL_CASES, VerificationReceipt, verify_task
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    extract_fenced_block,
    strip_think_block,
    task_of,
    task_row,
)
from actuator.probes.packs._loader import load_env_pack

_TEMPLATES = load_env_pack("kernel_bench_templates")
_REFERENCES: dict[str, str] = _TEMPLATES["pytorch_reference_templates"]
_CATALOG: dict[str, list[dict[str, Any]]] = _TEMPLATES["family_shape_specs"]
_DIMS: dict[str, dict[str, list[int]]] = load_env_pack("kernel_bench")
KERNEL_BENCH_FAMILIES: tuple[str, ...] = tuple(_CATALOG)

_Tensor = tuple[tuple[int, ...], str]
_BACKEND_WORDS = {
    "cuda_torch": ("GPU", "`torch.Tensor` on CUDA", "PyTorch CUDA"),
    "mlx_metal": ("Metal", "`mlx.core.array` on Apple Silicon Metal", "MLX Metal"),
}
_INPUT_SHAPES: dict[str, Callable[..., tuple[tuple[int, ...], ...]]] = {
    "dequantize_g64": lambda r, c: ((r, c), (r, c // 64)),
    "kv_append": lambda s, b, h, d: ((s, h, d), (b, h, d), (b,)),
    "gemv": lambda b, c, r: ((b, c), (r, c)),
    "gemm": lambda r, k, c: ((r, k), (k, c)),
    "rope": lambda *d: (d, (d[2], d[3] // 2), (d[2], d[3] // 2)),
    "causal_attn": lambda *d: (d, d, d),
    "scale_add": lambda *d: (d, d),
    "silu_mul": lambda *d: (d, d),
    "vec_dot": lambda *d: (d, d),
    "rmsnorm": lambda r, c: ((r, c), (c,)),
    "layernorm": lambda r, c: ((r, c), (c,), (c,)),
}
_INPUT_KINDS = {
    "dequantize_g64": ["int8", "positive_scale"],
    "kv_append": ["float", "float", "slot_indices"],
}
_KIND_DTYPES = {"int8": "int8", "slot_indices": "int32"}
_SMALL_AS_LISTED = frozenset(
    {"scale_add", "silu_mul", "gelu_tanh", "rmsnorm", "layernorm", "vec_dot", "topk8", "rope"}
)


def _known_family(op_family: str) -> str:
    if op_family not in _CATALOG:
        raise ValueError(
            f"Unknown kernel-bench op family {op_family!r}; expected {KERNEL_BENCH_FAMILIES}"
        )
    return op_family


def reference_torch_source(op_family: str) -> str:
    if op_family not in _REFERENCES:
        raise ValueError(f"Unsupported kernel-bench op_family: {op_family!r}")
    return (
        f"import torch\nREPLACED_COUNT = 1\n\n{_REFERENCES[op_family]}\n"
        "def run_kernel(*inputs, **kwargs):\n    return reference_torch(*inputs)\n"
    )


@dataclass(frozen=True)
class KernelTaskSpec:
    task_id: str
    op_family: str
    shape_label: str
    dtype: str
    inputs: tuple[_Tensor, ...]
    weights: tuple[_Tensor, ...]
    outputs: tuple[_Tensor, ...]
    bytes_touched: int
    reference_torch_code: str

    def as_dict(self) -> dict[str, Any]:
        tensors = {
            n: [[list(s), dt] for s, dt in getattr(self, n)]
            for n in ("inputs", "weights", "outputs")
        }
        return {**vars(self), **tensors}


@dataclass(frozen=True)
class KernelBenchGrade:
    task_id: str
    op_family: str
    compiled: bool = False
    parity_passed: bool = False
    speedup: float | None = None
    candidate_us: float | None = None
    baseline_us: float | None = None
    reward: float = 0.0
    error_class: str = ""
    receipt: VerificationReceipt | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            **vars(self),
            "reward": round(self.reward, 6),
            "receipt": self.receipt.as_dict() if self.receipt else None,
        }


def build_kernel_bench_catalog(families: Sequence[str] | None = None) -> list[KernelTaskSpec]:
    out = []
    for fam in KERNEL_BENCH_FAMILIES if families is None else families:
        for i, raw in enumerate(_CATALOG[_known_family(fam)]):
            ins, wts, outs = (
                tuple((tuple(s), dt) for s, dt in raw.get(p, ()))
                for p in ("inputs", "weights", "outputs")
            )
            out.append(
                KernelTaskSpec(
                    f"kbench-{fam}-{i}",
                    fam,
                    str(raw["label"]),
                    str(raw["dtype"]),
                    ins,
                    wts,
                    outs,
                    compute_bytes_touched(ins, outs, wts),
                    _REFERENCES[fam],
                )
            )
    return out


def _family_tensors(fam: str, dtype: str, variant: str) -> tuple[list[_Tensor], list[str]]:
    dims = _DIMS[fam][variant]
    shapes = _INPUT_SHAPES[fam](*dims) if fam in _INPUT_SHAPES else (tuple(dims),)
    kinds = _INPUT_KINDS.get(fam, ["float"] * len(shapes))
    outputs = {"quantize_g64": ["int8", dtype], "topk8": [dtype, "int32"]}.get(fam, [dtype])
    return [(s, _KIND_DTYPES.get(k, dtype)) for s, k in zip(shapes, kinds, strict=True)], outputs


def _timed_tensors(spec: KernelTaskSpec, backend: str) -> tuple[list[_Tensor], list[str]]:
    listed = [*spec.inputs, *spec.weights]
    small_ok = spec.op_family in _SMALL_AS_LISTED and sum(math.prod(s) for s, _ in listed) <= 8192
    if backend not in _BACKEND_WORDS and not small_ok:
        small, outputs = _family_tensors(spec.op_family, spec.dtype, "timed")
        return [(s, dt) for (s, _), (_, dt) in zip(small, listed, strict=True)], outputs
    return listed, [dt for _, dt in spec.outputs]


def build_family_case_specs(
    spec: KernelTaskSpec,
    *,
    backend: str = "auto",
    quick: bool = False,
    base_seed: int = 1337,
    timed_rounds: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    if backend == "auto":
        backend = resolve_kernel_backend("auto")
    fam = _known_family(spec.op_family)
    cases: list[dict[str, Any]] = []

    def add(stage: str, cid: str, seed: int, var: str, dt: str, **extra: Any) -> None:
        timed = stage == "timed"
        ins, outs = _timed_tensors(spec, backend) if timed else _family_tensors(fam, dt, var)
        cases.append(
            {
                "stage": stage,
                "case_id": cid,
                "dtype": dt,
                "input_specs": ins,
                "input_kinds": _INPUT_KINDS.get(fam, ["float"] * len(ins)),
                "slot_upper": ins[0][0][0] if fam == "kv_append" else None,
                "seed": base_seed + seed,
                "regime": "standard",
                "repeats": 1,
                "num_outputs": len(outs),
                "output_dtypes": outs,
                "timed": timed,
                **extra,
            }
        )

    add("smoke", "smoke_0", 1, "smoke", "fp32")
    skipped = ["shape_dtype_sweep", "adversarial_stability", "determinism", "edge_shapes"]
    if not quick:
        skipped = []
        sweeps = [(d, v) for d in ("fp16", "bf16", "fp32") for v in ("sweep_0", "sweep_1")]
        for i, (dt, var) in enumerate(sweeps):
            add("shape_dtype_sweep", f"sweep_{dt}_{var}_{i}", 100 + i, var, dt)
        for i, reg in enumerate(ADVERSARIAL_CASES):
            add("adversarial_stability", f"adv_{reg}", 200 + i, "adv", "fp32", regime=reg)
        add("determinism", "det_0", 300, "det", "fp32", repeats=3)
        for i in range(3):
            add("edge_shapes", f"edge_{i}", 400 + i, f"edge_{i}", spec.dtype)
    for i in range(max(1, int(5 if timed_rounds is None else timed_rounds))):
        add("timed", f"timed_fresh_{i}", 9001 + i * 1009, "timed", spec.dtype)
    return cases, skipped


def _grade_metrics(grades: Sequence[KernelBenchGrade]) -> dict[str, Any]:
    speedups = [
        g.speedup
        for g in grades
        if g.parity_passed and g.speedup is not None and math.isfinite(g.speedup) and g.speedup > 0
    ]
    n = len(grades)
    unfinished = sum(g.error_class == "incomplete_verification" for g in grades)
    mean_log = math.fsum(map(math.log, speedups)) / len(speedups) if speedups else None

    def rate(hits: int) -> float | None:
        return None if unfinished else (round(hits / n, 6) if n else 0.0)

    return {
        "count": n,
        "compile_rate": round(sum(g.compiled for g in grades) / n, 6) if n else 0.0,
        "not_fully_checked": unfinished,
        "parity_rate": rate(sum(g.parity_passed for g in grades)),
        "fast_p_1_2x": rate(sum(s >= 1.2 for s in speedups)),
        "fast_p_1_5x": rate(sum(s >= 1.5 for s in speedups)),
        "fast_p_2_0x": rate(sum(s >= 2.0 for s in speedups)),
        "geomean_speedup": None if mean_log is None else round(math.exp(mean_log), 6),
    }


class KernelBenchEnvironment(RolloutEnvironment):
    name = "kernel-bench"
    title = "GPU Kernel Benchmark (15 Families)"
    description = (
        "60 deterministic LLM-inference kernel optimization tasks across 15 op families with "
        "parent-graded parity, physical roofline floor, and decoupled speedup metrics."
    )

    def __init__(
        self,
        *,
        families: Sequence[str] | None = None,
        isolation: str = "subprocess_local",
        backend: str = "auto",
    ) -> None:
        self._catalog = build_kernel_bench_catalog(families)
        self._isolation = isolation
        self._backend: str | None = None
        self._backend_error: ActuatorRefusal | None = None
        try:
            self._backend = resolve_kernel_backend(backend)
        except ActuatorRefusal as exc:
            is_auto = str(backend or "auto").strip().lower() == "auto"
            if not is_auto or exc.code != "hardware_unsupported":
                raise
            self._backend_error = exc
        else:
            mode = str(isolation or "auto").strip().lower()
            if self._backend == "mlx_metal" and mode not in ("auto", "subprocess_local", "local"):
                if mode in ("docker_gpu", "docker_cpu", "docker"):
                    raise ActuatorRefusal(
                        f"backend='mlx_metal' cannot run under Docker isolation ({isolation!r}); "
                        "requires subprocess_local.",
                        code="compat_conflict",
                        facts={"backend": self._backend, "isolation": isolation},
                    )
                raise ValueError(f"Unsupported isolation mode {isolation!r}.")

    @property
    def catalog(self) -> list[KernelTaskSpec]:
        return list(self._catalog)

    def tasks(self) -> list[EnvironmentTask]:
        backend = self._backend or "cuda_torch"
        chip, inputs, library = _BACKEND_WORDS[backend]
        sys_p = self._system_prompt()[backend]
        out = []
        for s in self._catalog:
            meta = {**s.as_dict(), "backend": self._backend or "unavailable"}
            if backend == "mlx_metal":
                from actuator.kernels.mlx_backend import reference_mlx_source

                ref = reference_mlx_source(s.op_family)
                meta["reference_mlx_code"] = ref
            else:
                ref = reference_torch_source(s.op_family)
            prompt = (
                f"Optimize {chip} kernel for `{s.op_family}` (`{s.task_id}`, `{s.shape_label}`, "
                f"`{s.dtype}`).\nBackend: `{backend}` ({inputs}). Inputs: {s.inputs}, "
                f"Weights: {s.weights}, Outputs: {s.outputs}, Bytes: {s.bytes_touched}\n\n"
                f"Runnable {library} reference:\n```python\n{ref}```\n\n"
                "Return one ```python block defining `REPLACED_COUNT = 1` and "
                "`run_kernel(*inputs, **kwargs)`."
            )
            out.append(EnvironmentTask(prompt, s.op_family, meta, s.task_id, sys_p))
        return out

    def _verify(self, source: str, spec: KernelTaskSpec) -> VerificationReceipt:
        if self._backend is None:
            raise self._backend_error or ActuatorRefusal(
                "No supported GPU backend detected; kernel-opt requires CUDA or Apple Silicon MLX.",
                code="hardware_unsupported",
            )
        return verify_task(spec, source, backend=self._backend, isolation=self._isolation)

    def grade(
        self,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any],
        *,
        evaluator: Callable[[str, KernelTaskSpec], VerificationReceipt] | None = None,
    ) -> KernelBenchGrade:
        row = task_row(task)
        tid = str(row.get("task_id") or "")
        fam = str(row.get("op_family") or row.get("answer") or "")
        spec = next((s for s in self._catalog if s.task_id == tid), None) or next(
            (s for s in self._catalog if s.op_family == fam), None
        )
        if spec is None:
            return KernelBenchGrade(tid, fam, error_class="unknown_task")
        answer = strip_think_block(completion_text(completion))
        if answer is None:
            return KernelBenchGrade(spec.task_id, spec.op_family, error_class="truncated_reasoning")
        code = extract_fenced_block(answer, ("python", "py", "")) or answer.strip()
        if not code:
            return KernelBenchGrade(spec.task_id, spec.op_family, error_class="empty_candidate")
        receipt = (evaluator or self._verify)(code, spec)
        passed = bool(receipt.correct and receipt.status == "PASS")
        timing = receipt.timing
        timed = timing if passed and timing is not None and timing.valid else None
        speedup = timed.speedup if timed else None
        bonus = min(0.5, math.log2(speedup) / 4.0) if speedup and speedup > 1.0 else 0.0
        return KernelBenchGrade(
            spec.task_id,
            spec.op_family,
            compiled=receipt.compiled,
            parity_passed=passed,
            speedup=speedup,
            candidate_us=timed.candidate_us if timed else None,
            baseline_us=timing.baseline_us if timing is not None else None,
            reward=0.5 + bonus if passed else 0.0,
            error_class=receipt.error_class,
            receipt=receipt,
        )

    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        return self.grade(completion, task_of(state, task)).reward

    def summarize_results(self, grades: Sequence[KernelBenchGrade]) -> dict[str, Any]:
        overall = _grade_metrics(grades)
        return {
            "total_tasks": overall.pop("count"),
            **overall,
            "per_family": {
                f: _grade_metrics([g for g in grades if g.op_family == f])
                for f in sorted({g.op_family for g in grades})
            },
        }
