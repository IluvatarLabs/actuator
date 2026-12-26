"""Anti-cheat GPU kernel verification, graded by the parent, for CUDA and Apple Silicon MLX.

An untrusted kernel runs in a one-shot worker (``_worker.py``) on secret random inputs, saves its
outputs and exits. A second, trusted worker makes the same inputs again, runs the reference and grades
every output. Timings count only if they agree with the clocks and with what the memory bus can do.
"""

from __future__ import annotations

import hashlib
import math
import os
import secrets
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json, read_json
from actuator.io.safe_tree import check_regular_file
from actuator.kernels._worker import norm_dt, validate_kernel_source_ast
from actuator.kernels.roofline import PhysicalFloorCheck, RooflineMeasurement, check_physical_floor
from actuator.kernels.synthesize import kernel_source, knob_errors
from actuator.runtime.docker import confined, docker, inspect

STAGE_NAMES = ("smoke", "shape_dtype_sweep", "adversarial_stability", "determinism", "edge_shapes")
ADVERSARIAL_CASES = ("near_max", "near_zero", "mixed_scale", "all_zeros", "all_same")
_TOL_DEFAULT = {"fp32": (1e-5, 1e-4), "fp16": (1e-2, 1e-2), "bf16": (2e-2, 2e-2)}
_TOL_MATMUL = {"fp32": (1e-4, 1e-3), "fp16": (2e-2, 2e-2), "bf16": (3e-2, 3e-2)}
_TOL_SOFTMAX = {"fp32": (1e-5, 1e-4), "fp16": (5e-4, 1e-2), "bf16": (1e-3, 2e-2)}
_TOLERANCES = {
    "gemm": _TOL_MATMUL,
    "gemv": _TOL_MATMUL,
    "causal_attn": _TOL_MATMUL,
    "softmax": _TOL_SOFTMAX,
    "quantize_g64": _TOL_SOFTMAX,
    "topk8": {"fp32": (1e-5, 1e-4), "fp16": (5e-3, 1e-2), "bf16": (1e-2, 1e-2)},
}
_WORKER_SCRIPT = Path(__file__).resolve().with_name("_worker.py")
_DOCKER_IMAGE = (
    "pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime"
    "@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44"
)
_ENV_KEYS = (
    *("PATH", "HOME", "TMPDIR", "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "CUDA_PATH"),
    *("LD_LIBRARY_PATH", "TRITON_CACHE_DIR", "DYLD_LIBRARY_PATH"),
    *("DYLD_FALLBACK_LIBRARY_PATH", "METAL_DEVICE_WRAPPER_TYPE"),
)
_BROKEN_WITNESSES = ("t * 0 + 12345.6789", "t * float('nan')")


@dataclass(frozen=True)
class Backend:
    """How one GPU runtime is timed: output files, repeats per bracket, and default limits."""

    name: str
    tier: str
    device: str
    out_ext: str
    n_reps: int
    target_bracket_us: float
    timed_rounds: int
    timeout_s: float

    @property
    def is_cuda(self) -> bool:
        return self.name == "cuda_torch"


BACKENDS = {
    "cuda_torch": Backend("cuda_torch", "tier_0", "cuda:0", ".pt", 8, 3000.0, 5, 120.0),
    "mlx_metal": Backend("mlx_metal", "mlx_metal", "mps", ".npy", 6, 5000.0, 3, 60.0),
}


class CorrectnessGateError(RuntimeError):
    """Raised whenever latency or promotion is requested for an unverified kernel."""


@dataclass(frozen=True)
class StageResult:
    stage: str
    passed: bool
    skipped: bool = False
    cases_run: int = 0
    max_abs_err: float | None = None
    max_rel_err: float | None = None
    tol_atol: float = 0.0
    tol_rtol: float = 0.0
    signal_margin: float | None = None
    error_class: str = ""
    message: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TimingResult:
    valid: bool
    candidate_us: float | None = None
    baseline_us: float | None = None
    speedup: float | None = None
    rounds: int = 0
    interleaved: bool = False
    l2_flushed: bool = False
    timed_output_verified: bool = False
    physical_floor: PhysicalFloorCheck | None = None
    reason: str = ""
    worker_tier: str = "tier_0"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerificationReceipt:
    status: str
    correct: bool
    compiled: bool
    isolation_mode: str
    worker_tier: str
    replaced_count: int
    known_knobs_only: bool
    op_family: str = ""
    kernel_sha256: str = ""
    backend: str = "cuda_torch"
    device: str = "cuda:0"
    stages: list[StageResult] = field(default_factory=list)
    negative_control_passed: bool = False
    timing: TimingResult | None = None
    error_class: str = ""
    error_message: str = ""
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    def require_latency_us(self) -> float:
        if not self.correct or self.status != "PASS":
            raise CorrectnessGateError(
                f"Refusing latency for non-passing candidate "
                f"(status={self.status!r}, err={self.error_class!r})."
            )
        if self.timing is None or not self.timing.valid or self.timing.candidate_us is None:
            reason = self.timing.reason if self.timing else "none"
            raise CorrectnessGateError(f"Refusing invalid timing (reason={reason!r}).")
        return float(self.timing.candidate_us)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerifyOptions:
    """Everything about one verification besides the source, family, and backend."""

    case_specs: Sequence[Mapping[str, Any]] = ()
    reference_source: str = ""
    baseline_source: str | None = None
    baseline_us: float | None = None
    roofline: RooflineMeasurement | None = None
    knobs: Mapping[str, Any] | None = None
    allowed_knobs: Mapping[str, Sequence[int]] | None = None
    entrypoint: str = "run_kernel"
    timeout_s: float | None = None
    require_negative_control: bool = False


class _Rejected(Exception):
    """Where a candidate's verification stopped."""

    def __init__(self, error_class: str, message: str, status: str = "FAIL") -> None:
        super().__init__(message)
        self.verdict = {"status": status, "error_class": error_class, "error_message": message}


@dataclass
class _Run:
    """One verification: what was asked, and in ``seen`` what its receipt can say so far."""

    bk: Backend
    isolation: str
    op_family: str
    opts: VerifyOptions
    seen: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)


def resolve_isolation_mode(requested: str = "auto", *, backend: str | None = None) -> str:
    aliases = {"local": "subprocess_local", "docker": "docker_gpu"}
    mode = (requested or "auto").strip().lower()
    mode = aliases.get(mode, mode)
    if mode not in ("auto", "subprocess_local", "docker_gpu"):
        raise ValueError(f"Unsupported isolation mode {requested!r}.")
    if backend == "mlx_metal" and mode == "docker_gpu":
        raise ActuatorRefusal(
            f"backend='mlx_metal' cannot run under Docker isolation ({requested!r}).",
            code="compat_conflict",
            facts={"backend": backend, "isolation": requested},
        )
    if backend == "mlx_metal" or mode == "subprocess_local":
        return "subprocess_local"
    info = docker("info", "--format", "{{.Runtimes}}", timeout=5.0)
    nvidia = info is not None and info.returncode == 0 and "nvidia" in info.stdout.lower()
    if nvidia and inspect("image", _DOCKER_IMAGE, timeout=5.0):
        return "docker_gpu"
    if mode == "docker_gpu":
        raise RuntimeError(
            f"isolation={requested!r} requested docker_gpu, but Docker, its NVIDIA runtime or "
            f"the image is missing. This gets the image: docker pull {_DOCKER_IMAGE}"
        )
    return "subprocess_local"


def _scrubbed_env() -> dict[str, str]:
    kept = {k: os.environ[k] for k in _ENV_KEYS if k in os.environ}
    return {**kept, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}


def build_docker_run_cmd(
    *,
    container_name: str,
    work_dir: Path,
    script_path: Path,
    job_path: Path,
    docker_image: str = _DOCKER_IMAGE,
    gpu_device: int | str | None = None,
    scrubbed_env: Mapping[str, str] | None = None,
) -> list[str]:
    """Locked-down ``docker run`` for one isolated worker, as the user who owns ``work_dir``."""
    env = _scrubbed_env() if scrubbed_env is None else scrubbed_env
    raw = gpu_device if gpu_device is not None else env.get("CUDA_VISIBLE_DEVICES") or ""
    gpus = ",".join(p.strip() for p in str(raw).split(",") if p.strip())
    gpu = f'"device={gpus}"' if "," in gpus else (f"device={gpus}" if gpus else "all")
    options = ["--gpus", gpu, "-v", f"{work_dir}:{work_dir}:rw"]
    options += ["-v", f"{script_path}:{script_path}:ro"]
    # Triton loads the kernels it compiles from its cache there, which needs ``exec``.
    options += ["--tmpfs", "/tmp:rw,exec,size=512m"]
    return confined(
        container_name,
        docker_image,
        ["python3", "-P", str(script_path), str(job_path)],
        user=f"{os.getuid()}:{os.getgid()}",
        options=options,
        env={
            "TRITON_CACHE_DIR": "/tmp/triton_cache",
            "TMPDIR": "/tmp",
            "HOME": "/tmp",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        },
    )


def _run_worker(run: _Run, job: Mapping[str, Any], folder: Path) -> dict[str, Any]:
    """The answer of one worker process, or how it ended without one, with its log and time."""
    from actuator.runtime._process import run_group

    role = folder.name
    job_path = atomic_write_json(folder / "job.json", job, indent=None)
    env = _scrubbed_env()
    cmd = [sys.executable, "-P", str(_WORKER_SCRIPT), str(job_path)]
    container = ""
    if run.isolation == "docker_gpu" and "source" in job:
        container = f"actuator-kver-{role}-{uuid.uuid4().hex[:12]}"
        cmd = build_docker_run_cmd(
            container_name=container,
            work_dir=folder,
            script_path=_WORKER_SCRIPT,
            job_path=job_path,
            scrubbed_env=env,
        )
    limit = max(float(run.opts.timeout_s or run.bk.timeout_s), 120.0 if run.bk.is_cuda else 5.0)
    log = folder.with_suffix(".log")
    with log.open("wb") as out:
        ended = run_group(
            cmd, timeout=limit, stdout=out, env=env, grace_s=0.2, label=f"kernel {role}"
        )
    if container and ended.timed_out:
        docker("kill", container, timeout=5.0)
    said = log.read_bytes()[-4096:].decode("utf-8", errors="replace")
    parsed = None if ended.timed_out or ended.returncode != 0 else read_json(folder / "result.json")
    if parsed is None:
        kind = "timeout" if ended.timed_out else "worker_crash"
        why = (
            f"timed out after {limit}s"
            if ended.timed_out
            else f"exited (code={ended.returncode}): {said}"
        )
        parsed = {"ok": False, "error_class": kind, "error_message": f"{role}: {why}"}
    return {**parsed, "log": said, "wall_us": ended.seconds * 1e6}


def _schedule(run: _Run, out_dir: Path, *, timed: bool) -> list[dict[str, Any]]:
    """Every case with its tolerances and its runs, each with a fresh secret seed and the files its
    outputs go to. The repeats of an untimed case share a seed, so they must agree."""
    cases = []
    for index, raw in enumerate(run.opts.case_specs):
        if raw["timed"] and not timed:
            continue
        seeds = [secrets.randbits(63) for _ in range(run.bk.n_reps if raw["timed"] else 1)]
        runs = []
        for r, seed in enumerate(seeds if raw["timed"] else seeds * raw["repeats"]):
            names = (f"c{index}_r{r}_o{o}{run.bk.out_ext}" for o in range(raw["num_outputs"]))
            runs.append({"seed": seed, "paths": [str(out_dir / name) for name in names]})
        atol, rtol = _TOLERANCES.get(run.op_family, _TOL_DEFAULT)[norm_dt(raw["dtype"])]
        if run.op_family == "softmax" and not run.bk.is_cuda:
            atol = min(atol, 0.5 / raw["input_specs"][0][0][-1])
        cases.append({**raw, "seed": seeds[0], "atol": atol, "rtol": rtol, "runs": runs})
    return cases


def _device_times(ran: Mapping[str, Any], is_cuda: bool) -> tuple[list[float], str]:
    """A worker's rounds, fastest first, or what its own clock or ours says against them."""
    times = []
    for device_us, wall_us in ran.get("timing") or []:
        if not (math.isfinite(device_us) and device_us > 0.0):
            return [], "missing_or_malformed_event_timing"
        if wall_us < device_us * 0.80:
            return [], "event_wall_clock_mismatch"
        if is_cuda and device_us >= 2000.0 and wall_us > device_us * 4.0 + 150_000.0:
            return [], "event_wall_clock_upper_mismatch"
        times.append(device_us)
    if ran and ran["wall_us"] < sum(times) * 0.80:
        return [], "event_wall_clock_mismatch"
    return sorted(times), ""


def _timing(
    run: _Run, cand: Mapping[str, Any], base: Mapping[str, Any], rounds: int, touched: int
) -> TimingResult:
    is_cuda = run.bk.is_cuda
    calls = run.bk.n_reps * int(cand["cycles"])
    times, reason = _device_times(cand, is_cuda)
    base_times = _device_times(base, is_cuda)[0]

    def typical_us(brackets: list[float]) -> float | None:
        """Per call: the second-fastest of four or more CUDA rounds, else the median."""
        if not brackets or len(brackets) != rounds:
            return None
        return brackets[1 if is_cuda and rounds >= 4 else rounds // 2] / calls

    us = typical_us(times)
    base_us = typical_us(base_times)
    if run.opts.baseline_us is not None:
        base_us = float(run.opts.baseline_us)
    floor = None
    if us is None:
        reason = reason or "missing_or_malformed_timing"
    elif is_cuda and any(
        t is not None and t < 2.0 and brackets[0] < 200.0
        for t, brackets in ((us, times), (base_us, base_times or times))
    ):
        reason = "sub_resolution"
    roof = run.opts.roofline
    if not reason and roof is not None and touched > 0:
        tier = (touched > (48 << 20)) + bool(roof.theoretical_bw_bytes_per_s)
        floor = check_physical_floor(
            measured_us=us,
            bytes_touched=touched,
            sustained_bw_bytes_per_s=roof.sustained_bw_bytes_per_s,
            theoretical_bw_bytes_per_s=roof.theoretical_bw_bytes_per_s,
            tolerance_ratio=1.0 if is_cuda else (0.70, 0.85, 1.0)[tier],
        )
        reason = "" if floor.valid else floor.reason
    run.meta["k_cycles"] = int(cand["cycles"])
    run.meta["median_bracket_us"] = round(times[len(times) // 2], 3) if times else None
    return TimingResult(
        valid=not reason,
        candidate_us=None if reason else us,
        baseline_us=base_us or None,
        speedup=round(base_us / us, 4) if not reason and base_us else None,
        rounds=rounds,
        l2_flushed=is_cuda,
        timed_output_verified=True,
        physical_floor=floor,
        reason=reason or "ok",
        worker_tier=run.bk.tier,
    )


def _score_stage(name: str, cases: list[dict[str, Any]], graded: Mapping[str, Any]) -> StageResult:
    if not cases:
        return StageResult(name, False, skipped=True, message="skipped in quick mode")
    results = [graded[c["case_id"]] for c in cases]
    bad = next((r for r in results if not r["passed"]), None)
    margins = [r["signal_margin"] for r in results if r.get("signal_margin") is not None]
    return StageResult(
        stage=name,
        passed=bad is None,
        cases_run=len(cases),
        max_abs_err=max(r["max_abs_err"] for r in results) if bad is None else None,
        max_rel_err=max(r["max_rel_err"] for r in results) if bad is None else None,
        tol_atol=max(c["atol"] for c in cases),
        tol_rtol=max(c["rtol"] for c in cases),
        signal_margin=min(margins, default=None),
        error_class="" if bad is None else bad["error_class"],
        message="ok" if bad is None else bad["error_message"],
    )


def _judge(
    run: _Run, cases: list[dict[str, Any]], graded: Mapping[str, Any], cand: Any, base: Any
) -> None:
    """Score every stage, then the timed outputs, then the timing itself."""
    by_stage = {s: [c for c in cases if c["stage"] == s] for s in STAGE_NAMES}
    stages = [_score_stage(s, found, graded) for s, found in by_stage.items()]
    run.seen["stages"] = stages
    bad = next((s for s in stages if not s.passed and not s.skipped), None)
    if bad:
        raise _Rejected(bad.error_class, bad.message)

    def untimed(reason: str) -> TimingResult:
        return TimingResult(False, reason=reason, worker_tier=run.bk.tier)

    skipped = [s.stage for s in stages if s.skipped]
    if skipped:
        run.seen["timing"] = untimed("incomplete_verification_stages")
        message = f"stages skipped: {', '.join(skipped)}"
        raise _Rejected("incomplete_verification", message, status="INCOMPLETE")
    results = [graded[c["case_id"]] for c in cases if c["timed"]]
    if not results:
        raise _Rejected("missing_timed_output", "no timed cases scheduled")
    wrong = next((r for r in results if not r["passed"]), None)
    if wrong:
        run.seen["timing"] = untimed(f"timed_output_parity_failed:{wrong['error_class']}")
        message = f"timed output parity failed: {wrong['error_message']}"
        raise _Rejected(wrong["error_class"], message)
    touched = int(results[0]["bytes_touched"])
    roof = run.opts.roofline
    baseline = run.opts.baseline_source or run.opts.reference_source
    run.meta |= {
        "actual_timed_bytes_touched": touched,
        "timed_n_reps": run.bk.n_reps,
        "roofline_mode": roof.mode if roof else None,
        "roofline_sustained_bw_gbps": roof.effective_sustained_bw_gbps if roof else None,
        "baseline_kernel_sha256": hashlib.sha256(baseline.encode()).hexdigest(),
    }
    run.seen["timing"] = _timing(run, cand, base, len(results), touched)


def _verify(run: _Run, source: str) -> None:
    """Take one candidate through every check, raising ``_Rejected`` at the first it fails."""
    opts = run.opts
    problems = knob_errors(opts.knobs, opts.allowed_knobs)
    if problems:
        run.seen["known_knobs_only"] = False
        raise _Rejected("invalid_knobs", "; ".join(problems))
    ok, error_class, message = validate_kernel_source_ast(source, run.bk.name)
    if not ok:
        raise _Rejected(error_class, message)
    if opts.require_negative_control:
        if not verify_negative_control(
            op_family=run.op_family,
            backend=run.bk.name,
            isolation=run.isolation,
            reference_source=opts.reference_source,
            case_specs=opts.case_specs,
        ):
            raise ActuatorRefusal("Negative-control witness failed to reject broken kernel.")
        run.seen["negative_control_passed"] = True
    whole = {c["stage"] for c in opts.case_specs} >= set(STAGE_NAMES)
    with tempfile.TemporaryDirectory(prefix="actuator-kver-") as tmp:
        root = Path(tmp)
        out_dir = root / "candidate" / "out"
        out_dir.mkdir(parents=True)
        cases = _schedule(run, out_dir, timed=whole)
        timed = [c for c in cases if c["timed"]]
        job = {"backend": run.bk.name, "entrypoint": opts.entrypoint, "cases": cases}
        ask = {**job, "target_bracket_us": run.bk.target_bracket_us, "knobs": {}, "cycles": None}
        base: dict[str, Any] = {}
        if timed and opts.baseline_us is None and opts.baseline_source:
            asked = {**ask, "source": opts.baseline_source, "cases": timed, "save": False}
            base = _run_worker(run, asked, root / "baseline")
        asked = {**ask, "source": source, "knobs": dict(opts.knobs or {}), "save": True}
        asked["cycles"] = base.get("cycles")
        cand = _run_worker(run, asked, root / "candidate")
        run.seen.update({k: cand[k] for k in ("device", "compiled", "replaced_count") if k in cand})
        run.meta["stderr"] = cand["log"]
        if not cand["ok"]:
            raise _Rejected(cand["error_class"], cand["error_message"])
        if cand["replaced_count"] <= 0:
            message = f"REPLACED_COUNT == {cand['replaced_count']}; must be > 0"
            raise _Rejected("zero_replacements", message)
        inside = out_dir.resolve()
        for path in (Path(p) for c in cases for r in c["runs"] for p in r["paths"]):
            if check_regular_file(path, label=path.name, within_root=inside)[1] is not None:
                raise _Rejected("invalid_output_path", f"missing or unsafe output file {path.name}")
        asked = {**job, "reference_source": opts.reference_source or opts.baseline_source or ""}
        verdict = _run_worker(run, asked, root / "trusted")
    if not verdict["ok"]:
        run.meta["stderr"] = verdict["log"]
        raise _Rejected(verdict["error_class"], verdict["error_message"])
    _judge(run, cases, verdict["results"], cand, base)


def verify_kernel_candidate(
    *,
    candidate_source: str,
    op_family: str,
    backend: str | Backend = "cuda_torch",
    isolation: str = "subprocess_local",
    **options: Any,
) -> VerificationReceipt:
    """Process-separated, parent-graded verification and timing of one untrusted GPU kernel."""
    opts = VerifyOptions(**options)
    name = str(getattr(backend, "name", backend) or "cuda_torch").strip().lower()
    if name not in BACKENDS:
        raise ActuatorRefusal(
            f"Unsupported backend {backend!r}; expected 'cuda_torch' or 'mlx_metal'.",
            code="hardware_unsupported",
            facts={"backend": name, "supported": sorted(BACKENDS)},
        )
    bk = backend if isinstance(backend, Backend) else BACKENDS[name]
    if opts.baseline_source:
        ok, error_class, message = validate_kernel_source_ast(opts.baseline_source, name)
        if not ok:
            raise ValueError(f"Invalid baseline_source ({error_class}): {message}")
    mode = resolve_isolation_mode(isolation, backend=name)
    seen = {
        "compiled": False,
        "isolation_mode": mode,
        "worker_tier": bk.tier,
        "replaced_count": 0,
        "known_knobs_only": True,
        "op_family": op_family,
        "kernel_sha256": hashlib.sha256(candidate_source.encode()).hexdigest(),
        "backend": name,
        "device": bk.device,
    }
    run = _Run(bk, mode, op_family, opts, seen)
    began = time.perf_counter_ns()
    verdict = {"status": "PASS"}
    try:
        _verify(run, candidate_source)
    except _Rejected as exc:
        verdict = exc.verdict
    run.meta["parent_wall_us"] = round((time.perf_counter_ns() - began) / 1000.0, 3)
    correct = verdict["status"] == "PASS"
    return VerificationReceipt(**verdict, **seen, correct=correct, raw_metadata=run.meta)


def reference_source(op_family: str, backend: str) -> str:
    """The trusted reference kernel every candidate of ``op_family`` is graded and timed against."""
    if backend == "mlx_metal":
        return kernel_source(backend, op_family)
    from actuator.probes.envs.kernel_bench import reference_torch_source

    return reference_torch_source(op_family)


def verify_task(
    spec: Any,
    source: str,
    *,
    backend: str | Backend = "cuda_torch",
    quick: bool = False,
    timed_rounds: int | None = None,
    timed_shapes: str | None = None,
    **options: Any,
) -> VerificationReceipt:
    """Verify one kernel-bench task on either backend: its reference, its cases, its roofline."""
    from actuator.probes.envs.kernel_bench import build_family_case_specs

    bk = backend if isinstance(backend, Backend) else BACKENDS[backend]
    if not bk.is_cuda and options.get("roofline") is None:
        from actuator.kernels.mlx_backend import default_metal_roofline

        options["roofline"] = default_metal_roofline()
    cases, _ = build_family_case_specs(
        spec,
        backend=timed_shapes or bk.name,
        quick=quick,
        timed_rounds=max(1, int(timed_rounds or bk.timed_rounds)),
    )
    reference = reference_source(spec.op_family, bk.name)
    options["baseline_source"] = options.get("baseline_source") or reference
    receipt = verify_kernel_candidate(
        candidate_source=source,
        op_family=spec.op_family,
        backend=bk,
        reference_source=reference,
        case_specs=cases,
        **options,
    )
    receipt.raw_metadata["shape_label"] = spec.shape_label
    return receipt


def verify_negative_control(
    *,
    op_family: str,
    reference_source: str,
    case_specs: Sequence[Mapping[str, Any]],
    backend: str = "cuda_torch",
    isolation: str = "subprocess_local",
) -> bool:
    """Prove the gate is live: the reference with wrong values or NaN outputs must FAIL smoke."""
    base = reference_source.replace("def run_kernel(", "def _reference(", 1)
    receipts = [
        verify_kernel_candidate(
            candidate_source=(
                f"{base}\ndef _broken(t):\n    return {expr}\ndef run_kernel(*xs, **kw):\n"
                "    out = _reference(*xs, **kw)\n    many = isinstance(out, (tuple, list))\n"
                "    return tuple(_broken(t) for t in out) if many else _broken(out)\n"
            ),
            op_family=op_family,
            backend=backend,
            isolation=isolation,
            reference_source=reference_source,
            case_specs=[c for c in case_specs if c["stage"] == "smoke"],
        )
        for expr in _BROKEN_WITNESSES
    ]
    classes = [r.error_class if r.status == "FAIL" else "" for r in receipts]
    return classes == ["numerical_mismatch", "non_finite_output"]
