"""One-shot GPU worker: runs an untrusted kernel over its cases, or grades what one wrote.

Runs as a script beside a ``job.json`` (also inside Docker), so nothing here imports ``actuator``, and
torch, mlx and numpy load late. The answer goes to ``result.json``; whatever is printed is only a log.
"""

from __future__ import annotations

import ast
import builtins
import functools
import json
import math
import os
import re
import secrets
import sys
import time
from collections.abc import Callable
from typing import Any

_ROOTS = r"math|cmath|functools|itertools|operator|typing|torch|triton|numpy|scipy"
_TORCH_BANNED = r"torch\._C|torch\.cuda\.(Event|event|_utils)"
_NAMES = (
    r"__(builtins|subclasses|globals|closure|code|import|loader|spec|bases|mro|class|dict"
    r"|getattribute|setattr|delattr|traceback)__"
    r"|f_(locals|globals|back|builtins|code)|(gi|cr|ag|tb)_frame|_getframe"
    r"|eval|exec|compile|open|getattr|setattr|delattr|globals|locals|vars|dir|breakpoint|input"
    r"|memoryview|id|data_ptr|storage|untyped_storage|typed_storage|_C|Event"
    r"|os|sys|subprocess|socket|ctypes|shutil|importlib|multiprocessing|pathlib|inspect|pickle"
    r"|save|savez|savez_compressed|savetxt|tofile|memmap|hub|cpp_extension|load_library"
)
_MLX_NAMES = (
    r"set_default_(device|stream)|set_(cache|wired|memory)_limit|clear_cache|reset_peak_memory"
    r"|load|save_safetensors|save_gguf|(export|import)_function|metal"
)


class _Policy:
    """What a candidate kernel may import and name on one backend."""

    def __init__(self, modules: str, banned_modules: str, names: str, star_banned: str) -> None:
        self.module_ok = re.compile(modules).fullmatch
        self.module_bad = re.compile(rf"({banned_modules})(\..*)?").fullmatch
        self.name_bad = re.compile(names).fullmatch
        self.star_bad = re.compile(rf"({star_banned})(\..*)?").fullmatch


SANDBOX_POLICIES = {
    "cuda_torch": _Policy(rf"({_ROOTS})(\..*)?", _TORCH_BANNED, _NAMES, r"torch\.cuda"),
    "mlx_metal": _Policy(
        rf"({_ROOTS})(\..*)?|mlx|mlx\.(core|nn|utils)(\..*)?",
        rf"{_TORCH_BANNED}|mlx\.core\.metal|mlx\.(metal|distributed|extension)",
        rf"{_NAMES}|{_MLX_NAMES}",
        "mlx|torch",
    ),
}
_UNSAFE_BUILTIN = re.compile(rf"_.*|{_NAMES}|exit|quit|help|license|credits|copyright").fullmatch
# dtype: (its name in torch and mlx, bytes per element)
_DTYPES = {
    "fp16": ("float16", 2),
    "bf16": ("bfloat16", 2),
    "fp32": ("float32", 4),
    "fp64": ("float64", 8),
    "int8": ("int8", 1),
    "int4": ("int8", 1),
    "int32": ("int32", 4),
    "int64": ("int64", 8),
}
_INT_GEN = {"int8": (-127, 127, 32.0, 17), "int4": (-8, 7, 3.5, 3)}
_REGIME_SCALE = {"near_max": 512.0, "near_zero": 1e-3}


def norm_dt(dtype: str) -> str:
    name = str(dtype or "fp32").strip().lower().removeprefix("torch.")
    return next((short for short, (full, _) in _DTYPES.items() if full == name), name)


def mix64_seed(seed: int, rep: int) -> int:
    """An independent seed for draw ``rep`` of ``seed`` (SplitMix64)."""
    x = (seed + (rep + 1) * 0x9E3779B97F4A7C15) % 2**64
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 % 2**64
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB % 2**64
    return (x ^ (x >> 31)) % 2**63


def _module_error(module: str, policy: _Policy) -> str | None:
    if policy.module_bad(module):
        return f"forbidden kernel module {module!r}"
    return None if policy.module_ok(module) else f"disallowed kernel import {module!r}"


def _from_import_error(base: str, names: list[Any], level: int, policy: _Policy) -> str | None:
    if level > 0:
        return "relative imports are forbidden in kernel sandbox"
    if base == "__future__":
        only_annotations = all(name == "annotations" for name, _ in names)
        return None if only_annotations else "only 'from __future__ import annotations' is allowed"
    err = _module_error(base, policy)
    for name, alias in names:
        if err:
            break
        if (name == "*" and policy.star_bad(base)) or any(
            policy.name_bad(n) for n in (name, alias or "")
        ):
            err = f"forbidden imported name {name!r} from {base!r}"
        else:
            err = _module_error(f"{base}.{name}", policy)
    return err


def _node_error(node: ast.AST, policy: _Policy) -> str | None:
    if isinstance(node, ast.Import):
        for a in node.names:
            if a.asname and policy.name_bad(a.asname):
                return f"forbidden import alias {a.asname!r}"
            err = _module_error(a.name, policy)
            if err:
                return err
    if isinstance(node, ast.ImportFrom):
        names = [(a.name, a.asname) for a in node.names]
        return _from_import_error(node.module or "", names, node.level or 0, policy)
    if isinstance(node, ast.Name) and policy.name_bad(node.id):
        return f"forbidden identifier {node.id!r} in kernel source"
    if isinstance(node, ast.Attribute) and policy.name_bad(node.attr):
        return f"forbidden attribute {node.attr!r} in kernel source"
    return None


def validate_kernel_source_ast(source: str, backend: str = "cuda_torch") -> tuple[bool, str, str]:
    """Static AST sandbox blocking non-kernel imports and frame/reflection escapes."""
    try:
        tree = ast.parse(source, filename="<kernel_module>")
    except SyntaxError as exc:
        return False, "compile_error", f"SyntaxError: {exc}"
    errors = (_node_error(node, SANDBOX_POLICIES[backend]) for node in ast.walk(tree))
    err = next((e for e in errors if e), None)
    return (False, "forbidden_kernel_construct", err) if err else (True, "", "")


def build_safe_builtins(backend: str = "cuda_torch") -> dict[str, Any]:
    policy = SANDBOX_POLICIES[backend]
    real_import = builtins.__import__

    def _safe_import(
        name: str, globs: Any = None, locs: Any = None, fromlist: Any = (), level: int = 0
    ) -> Any:
        names = [(str(i), None) for i in (fromlist or ())]
        err = _from_import_error(str(name or ""), names, level or 0, policy)
        if err:
            raise ImportError(err)
        return real_import(name, globs, locs, fromlist, level)

    safe = {k: v for k, v in vars(builtins).items() if not _UNSAFE_BUILTIN(k)}
    return {**safe, "__build_class__": builtins.__build_class__, "__import__": _safe_import}


class _Cuda:
    """CUDA through torch. Every call timing or saving relies on is bound here, before any kernel
    code runs and could replace it."""

    max_cycles = 256
    pool_bytes = 128 << 20
    default_replaced = 1
    lazy = False
    tensor_name = "CUDA torch.Tensor"

    def __init__(self) -> None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("backend='cuda_torch' requires an available CUDA GPU.")
        self.lib = self.xp = torch
        self.device = f"cuda:{torch.cuda.current_device()}"
        self.on_device = {"device": torch.device(self.device)}
        self.tensor = torch.Tensor
        self.equal = torch.equal
        self._save = torch.save
        self._matmul = torch.matmul
        self._set_stream = torch.cuda.set_stream
        self._stream = torch.cuda.current_stream()
        self._sync = torch._C._cuda_synchronize
        self._event = torch._C._CudaEventBase
        self._began = torch.cuda.Event(enable_timing=True)
        self._ended = torch.cuda.Event(enable_timing=True)
        self._flush_l2 = torch.empty(16 << 20, dtype=torch.int32, **self.on_device).zero_
        self._square = torch.randn((1024, 1024), dtype=torch.float16, **self.on_device)

    def _seeded(self, seed: int) -> dict[str, Any]:
        generator = self.lib.Generator(**self.on_device)
        return {"generator": generator.manual_seed(seed), **self.on_device}

    def permutation(self, n: int, seed: int) -> Any:
        return self.lib.randperm(n, **self._seeded(seed))

    def uniform(self, dims: tuple[int, ...], seed: int) -> Any:
        return self.lib.rand(dims, dtype=self.lib.float32, **self._seeded(seed)) * 2.0 - 1.0

    def cast(self, x: Any, dtype: Any) -> Any:
        return x.to(dtype)

    def finish(self, tensors: Any) -> None:
        self._set_stream(self._stream)
        self._sync()

    def time(self, body: Callable[[], None]) -> float:
        """Microseconds ``body`` took, between two device events on the worker's own stream."""
        self._set_stream(self._stream)
        self._event.record(self._began, self._stream)
        body()
        self._set_stream(self._stream)
        self._event.record(self._ended, self._stream)
        self._event.synchronize(self._ended)
        return float(self._event.elapsed_time(self._began, self._ended)) * 1000.0

    def ready(self, ms: float) -> None:
        """Clocks raised by ``ms`` of matrix products, then nothing of the inputs left in L2."""

        def burn() -> None:
            for _ in range(4):
                self._matmul(self._square, self._square)

        spent = 0.0
        while spent < ms * 1000.0:
            spent += self.time(burn)
        self._flush_l2()
        self._flush_l2()

    def save(self, x: Any, path: str) -> None:
        self._save(x.detach().cpu(), path)

    def load(self, path: str) -> Any:
        return self.lib.load(path, map_location=self.device, weights_only=True)

    def as_float(self, x: Any) -> Any:
        return x.detach().float()


class _Mlx:
    """Apple Silicon Metal through MLX, bound the same way."""

    max_cycles = 2048
    pool_bytes = 1 << 30
    default_replaced = 0
    lazy = True
    tensor_name = "mlx.core.array"
    device = "mps"
    on_device: dict[str, Any] = {}

    def __init__(self) -> None:
        import mlx.core as mx
        import numpy

        if not mx.metal.is_available():
            raise RuntimeError("mlx.core.metal.is_available() is False")
        self.lib = mx
        self.xp = numpy
        self.tensor = mx.array
        self.equal = mx.array_equal
        self.load = mx.load
        self._save = mx.save
        self.finish = mx.eval
        self._clock = time.perf_counter_ns
        self._use_gpu = functools.partial(mx.set_default_device, mx.gpu)
        self._use_gpu()

    def permutation(self, n: int, seed: int) -> Any:
        return self.lib.random.permutation(n, key=self.lib.random.key(seed % 2**31))

    def uniform(self, dims: tuple[int, ...], seed: int) -> Any:
        return self.lib.random.uniform(-1.0, 1.0, dims, key=self.lib.random.key(seed % 2**31))

    def cast(self, x: Any, dtype: Any) -> Any:
        return x.astype(dtype)

    def time(self, body: Callable[[], None]) -> float:
        self._use_gpu()
        began = self._clock()
        body()
        return (self._clock() - began) / 1000.0

    def ready(self, ms: float) -> None:
        """Metal has no clocks to raise and no cache to flush from here."""

    def save(self, x: Any, path: str) -> None:
        self._save(path, x)

    def as_float(self, x: Any) -> Any:
        return self.xp.array(x.astype(self.lib.float32))


_BACKENDS = {"cuda_torch": (_Cuda, "cuda_unavailable"), "mlx_metal": (_Mlx, "mlx_unavailable")}


def _gen_tensor(bk: Any, shape: Any, dtype: str, seed: int, case: dict[str, Any], kind: str) -> Any:
    """One input, the same in every process that is given the same seed."""
    lib = bk.lib
    dims = tuple(shape)
    dt = norm_dt(dtype)
    out_dt = getattr(lib, _DTYPES[dt][0])
    regime = case["regime"]
    if kind == "slot_indices":
        numel = math.prod(dims)
        order = bk.permutation(max(numel, int(case["slot_upper"] or numel)), seed)
        return bk.cast(order[:numel].reshape(dims), out_dt)
    if regime == "all_zeros":
        return lib.zeros(dims, dtype=out_dt, **bk.on_device)
    if regime == "all_same":
        same = 0.05 if kind == "positive_scale" else 0.42
        fill = _INT_GEN[dt][3] if dt in _INT_GEN else same
        return lib.full(dims, fill, dtype=out_dt, **bk.on_device)
    base = bk.uniform(dims, seed)
    if regime == "mixed_scale":
        idx = lib.arange(math.prod(dims), dtype=lib.int32, **bk.on_device) % 4
        scale = lib.where(idx == 0, 128.0, lib.where(idx == 1, 1e-2, 1.0))
        base = base * bk.cast(scale, lib.float32).reshape(dims)
    else:
        base = base * _REGIME_SCALE.get(regime, 2.0)
    if kind == "positive_scale":
        return bk.cast(abs(base) * 0.05 + 0.01, out_dt)
    if dt in _INT_GEN:
        lo, hi, mul, _ = _INT_GEN[dt]
        return bk.cast(lib.clip(lib.round(base * mul), lo, hi), out_dt)
    return bk.cast(base, out_dt)


def _make_inputs(bk: Any, case: dict[str, Any], seed: int) -> list[Any]:
    made = [
        _gen_tensor(bk, shape, dtype, mix64_seed(seed, i), case, kind)
        for i, ((shape, dtype), kind) in enumerate(zip(case["input_specs"], case["input_kinds"]))
    ]
    bk.finish(made)
    return made


def _concrete(bk: Any, out: Any, count: int) -> list[Any]:
    """The ``count`` tensors a kernel returned, refusing subclasses and other stand-ins."""
    items = [out] if count == 1 else out
    if type(items) not in (tuple, list) or len(items) != count:
        raise TypeError(f"expected tuple/list of {count} outputs, got {type(out).__name__}")
    for x in items:
        if type(x) is not bk.tensor or not getattr(x, "is_cuda", True):
            raise TypeError(f"expected concrete {bk.tensor_name}, got {type(x).__name__}")
    return list(items)


def _bracket(
    bk: Any, call: Callable[..., Any], cycles: list[Any], graded: int
) -> tuple[list[Any], float, float]:
    """Run every input set of every cycle in one timed stretch: the outputs of cycle ``graded``, its
    microseconds by the device and by the wall clock."""
    kept: list[Any] = []

    def body() -> None:
        for index, cycle in enumerate(cycles):
            outs = [call(*inputs) for inputs in cycle]
            if bk.lazy:
                bk.finish(outs)
            if index == graded:
                kept.extend(outs)

    began = time.perf_counter_ns()
    us = bk.time(body)
    bk.finish(kept)
    return kept, us, (time.perf_counter_ns() - began) / 1000.0


def _cycles_for(bk: Any, call: Callable[..., Any], case: dict[str, Any], target_us: float) -> int:
    """How many cycles of the case's runs fill ``target_us``, after warming the kernel up."""
    runs = len(case["runs"])
    for i in range(3):
        bk.finish([call(*_make_inputs(bk, case, mix64_seed(case["seed"], 0x10000 + i)))])
    bk.ready(150.0)
    spent = []
    for probe in range(1, 4):
        seeds = [mix64_seed(case["seed"], 0x20000 * probe + i) for i in range(runs)]
        inputs = [_make_inputs(bk, case, seed) for seed in seeds]
        spent.append(_bracket(bk, call, [inputs], 0)[1])
    fits = bk.pool_bytes // max(1, runs * sum(x.nbytes for x in inputs[0]))
    wanted = math.ceil(target_us / max(1.0, min(spent)))
    return max(1, min(wanted, fits, bk.max_cycles))


def _run_cases(bk: Any, call: Callable[..., Any], job: dict[str, Any]) -> dict[str, Any]:
    """Answer every case: each run once, or for a timed case all runs together, repeated over other
    fresh inputs so that no result can be reused. Which repeat is graded is drawn at random."""
    cycles = int(job["cycles"] or 0)
    timing: list[tuple[float, float]] = []
    for case in job["cases"]:
        runs = case["runs"]
        if not case["timed"]:
            outs = []
            for run in runs:
                outs.append(call(*_make_inputs(bk, case, run["seed"])))
                bk.finish(outs[-1:])
        else:
            if not timing:
                wanted = _cycles_for(bk, call, case, job["target_bracket_us"])
                cycles = cycles or wanted
            pool = [[_make_inputs(bk, case, run["seed"]) for run in runs]]
            for c in range(1, cycles):
                seeds = [mix64_seed(run["seed"], 0x40000 + c) for run in runs]
                pool.append([_make_inputs(bk, case, seed) for seed in seeds])
            graded = secrets.randbelow(cycles)
            pool.insert(graded, pool.pop(0))
            bk.ready(15.0)
            outs, device_us, wall_us = _bracket(bk, call, pool, graded)
            timing.append((device_us, wall_us))
        for run, out in zip(runs, outs if job["save"] else [], strict=False):
            for x, path in zip(_concrete(bk, out, len(run["paths"])), run["paths"], strict=True):
                bk.save(x, path)
    return {"cycles": cycles, "timing": timing}


def _failure(error_class: str, message: str, **known: Any) -> dict[str, Any]:
    return {"ok": False, "error_class": error_class, "error_message": message, **known}


def run_candidate(bk: Any, job: dict[str, Any], folder: str) -> dict[str, Any]:
    """Load one kernel under the sandbox's builtins and run it over the job's cases."""
    path = os.path.join(folder, "cand_module.py")  # Triton reads a kernel's source from its file
    namespace = {"__name__": "__actuator_kernel__", "__file__": path}
    namespace["__builtins__"] = build_safe_builtins(job["backend"])
    known: dict[str, Any] = {"device": bk.device}
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(job["source"])
        exec(compile(job["source"], path, "exec"), namespace)
    except (Exception, SystemExit) as exc:
        return _failure("compile_error", f"{type(exc).__name__}: {exc}", **known)
    kernel = namespace.get(job["entrypoint"])
    if not callable(kernel):
        return _failure("missing_entrypoint", f"missing callable {job['entrypoint']!r}", **known)
    replaced = namespace.get("REPLACED_COUNT", bk.default_replaced)
    if type(replaced) is not int:
        return _failure("load_error", f"REPLACED_COUNT must be int, got {replaced!r}", **known)
    known |= {"compiled": True, "replaced_count": replaced}
    try:
        ran = _run_cases(bk, lambda *inputs: kernel(*inputs, **job["knobs"]), job)
    except (Exception, SystemExit) as exc:
        concrete = isinstance(exc, TypeError) and "expected concrete" in str(exc)
        error_class = "non_concrete_output" if concrete else "runtime_error"
        return _failure(error_class, f"{type(exc).__name__}: {exc}", **known)
    return {"ok": True, **known, **ran}


def compare_arrays(
    xp: Any, ref: Any, cand: Any, atol: float, rtol: float, *, need_margin: bool
) -> tuple[str, str, float, float, float | None]:
    """Elementwise ``atol + rtol * |ref|`` parity with NaN/Inf agreement and a signal-margin gate:
    error class, message, largest absolute and relative error, margin."""
    if tuple(ref.shape) != tuple(cand.shape):
        shapes = f"{tuple(ref.shape)} != {tuple(cand.shape)}"
        return "shape_mismatch", shapes, 0.0, 0.0, None
    finite = xp.isfinite(ref)
    if bool((finite & ~xp.isfinite(cand)).any()):
        return "non_finite_output", "NaN/Inf where ref is finite", 0.0, 0.0, None
    inf_differs = xp.isinf(ref) & (~xp.isinf(cand) | ((ref > 0) != (cand > 0)))
    if bool((xp.isnan(ref) != xp.isnan(cand)).any()) or bool(inf_differs.any()):
        return "non_finite_mismatch", "non-finite mismatch", 0.0, 0.0, None
    if not bool(finite.any()):
        return "", "ok", 0.0, 0.0, None
    mag = abs(ref[finite])
    err = abs(cand[finite] - ref[finite])
    max_abs = float(err.max())
    max_rel = float((err / xp.clip(mag, 1e-12, None)).max())
    peak = float(mag.max())
    tolerance = atol + rtol * peak
    margin = peak / tolerance if tolerance > 0.0 and peak > 0.0 else None
    found = ("", "ok")
    if bool((err > (atol + rtol * mag)).any()):
        found = ("numerical_mismatch", f"max_abs={max_abs:.6g}")
    elif need_margin and margin is not None and margin < 1.0:
        found = ("insufficient_signal_margin", f"margin {margin:.4f}x < 1.0x")
    return *found, max_abs, max_rel, margin


def _grade_case(bk: Any, reference: Callable[..., Any], case: dict[str, Any]) -> dict[str, Any]:
    """Rerun the reference on each run's inputs and hold the saved outputs against it."""
    name = case["case_id"]
    dtypes = [norm_dt(dt) for dt in case["output_dtypes"]]
    sizes = [_DTYPES[dt][1] for dt in (*(norm_dt(d) for _, d in case["input_specs"]), *dtypes)]
    seen: dict[str, Any] = {"max_abs_err": 0.0, "max_rel_err": 0.0, "signal_margin": None}
    seen |= {"passed": False, "bytes_touched": 0}
    first: list[Any] = []
    for run in case["runs"]:
        inputs = _make_inputs(bk, case, run["seed"])
        refs = _concrete(bk, reference(*inputs), len(dtypes))
        bk.finish(refs)
        touched = zip([*inputs, *refs], sizes, strict=True)
        seen["bytes_touched"] = sum(math.prod(x.shape) * size for x, size in touched)
        outs = [_concrete(bk, bk.load(path), 1)[0] for path in run["paths"]]
        if case["stage"] == "determinism":
            first = first or outs
            if not all(a.dtype == b.dtype and bool(bk.equal(a, b)) for a, b in zip(first, outs)):
                return seen | _failure("non_deterministic", f"bitwise mismatch on {name}")
        for i, (ref, out, dt) in enumerate(zip(refs, outs, dtypes, strict=True)):
            exact = dt.startswith("int")
            tolerances = (0.0, 0.0) if exact else (case["atol"], case["rtol"])
            signal = not exact and case["regime"] not in ("all_zeros", "near_zero")
            error_class, message, max_abs, max_rel, margin = compare_arrays(
                bk.xp, bk.as_float(ref), bk.as_float(out), *tolerances, need_margin=signal
            )
            margins = [m for m in (seen["signal_margin"], margin) if m is not None]
            seen["max_abs_err"] = max(seen["max_abs_err"], max_abs)
            seen["max_rel_err"] = max(seen["max_rel_err"], max_rel)
            seen["signal_margin"] = min(margins, default=None)
            if error_class:
                return seen | _failure(error_class, f"{name}[{i}]: {message}")
    return seen | {"passed": True, "error_class": "", "error_message": "ok"}


def grade_job(bk: Any, job: dict[str, Any]) -> dict[str, Any]:
    """Grade every case's saved outputs with the trusted reference kernel."""
    namespace: dict[str, Any] = {"__name__": "__actuator_trusted_ref__"}
    try:
        exec(compile(job["reference_source"], "<trusted_reference>", "exec"), namespace)
        reference = namespace[job["entrypoint"]]
    except Exception as exc:
        return _failure("reference_error", f"{type(exc).__name__}: {exc}", device=bk.device)
    results = {}
    for case in job["cases"]:
        try:
            results[case["case_id"]] = _grade_case(bk, reference, case)
        except Exception as exc:
            results[case["case_id"]] = _failure(
                "verify_error", f"{case['case_id']}: {type(exc).__name__}: {exc}", passed=False
            )
    return {"ok": True, "device": bk.device, "results": results}


def main() -> None:
    job_path = os.path.abspath(sys.argv[1])
    folder = os.path.dirname(job_path)
    with open(job_path, encoding="utf-8") as fh:
        job = json.load(fh)
    os.unlink(job_path)
    opened, unavailable = _BACKENDS[job["backend"]]
    try:
        bk = opened()
    except Exception as exc:
        result = _failure(unavailable, f"{type(exc).__name__}: {exc}", device="cpu")
    else:
        result = grade_job(bk, job) if "reference_source" in job else run_candidate(bk, job, folder)
    with open(os.path.join(folder, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
