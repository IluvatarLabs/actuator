"""Anti-cheat parent-graded GPU kernel verifier.

Candidate code runs inside an isolated dumb worker subprocess
(``actuator/kernels/_worker.py``); after exit, a trusted parent oracle grades
all 5 stages, timed outputs, wall-clock cross-checks, and HBM roofline.
Pure stdlib at import time; zero top-level ``torch`` imports.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import secrets
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from actuator.kernels._worker import (
    ALLOWED_KERNEL_IMPORT_ROOTS,
    FORBIDDEN_KERNEL_MODULE_PREFIXES,
    FORBIDDEN_KERNEL_NAMES,
    cast_scalar as cast_value_to_dtype,
    gen_det_floats,
    gen_py_tensor as _generate_typed_tensor,
    mix64_seed as _mix64_seed,
    norm_dt as _normalize_dtype_tag,
    validate_kernel_source_ast,
    write_f64 as write_binary_f64,
)
from actuator.kernels.roofline import (
    DTYPE_ITEMSIZE_BYTES,
    PhysicalFloorCheck,
    RooflineMeasurement,
    check_physical_floor,
    compute_bytes_touched,
)

__all__ = [
    "ADVERSARIAL_CASES",
    "ALLOWED_KERNEL_IMPORT_ROOTS",
    "DTYPE_TOLERANCES",
    "EDGE_PRIME_SHAPES",
    "FORBIDDEN_KERNEL_MODULE_PREFIXES",
    "FORBIDDEN_KERNEL_NAMES",
    "ISOLATION_DOCKER_GPU",
    "ISOLATION_SUBPROCESS_LOCAL",
    "STAGE_NAMES",
    "CorrectnessGateError",
    "KnobSpec",
    "StageResult",
    "TimingResult",
    "VerificationReceipt",
    "build_docker_run_cmd",
    "cast_nested_to_dtype",
    "cast_value_to_dtype",
    "compare_buffers_strict",
    "generate_deterministic_input",
    "read_binary_f64",
    "resolve_isolation_mode",
    "validate_kernel_source_ast",
    "validate_knobs",
    "verify_kernel_candidate",
    "verify_negative_control",
    "write_binary_f64",
]

ISOLATION_DOCKER_GPU = "docker_gpu"
ISOLATION_SUBPROCESS_LOCAL = "subprocess_local"
STAGE_NAMES: tuple[str, ...] = (
    "smoke",
    "shape_dtype_sweep",
    "adversarial_stability",
    "determinism",
    "edge_shapes",
)
ADVERSARIAL_CASES: tuple[str, ...] = (
    "near_max",
    "near_zero",
    "mixed_scale",
    "all_zeros",
    "all_same",
)
EDGE_PRIME_SHAPES: tuple[int, ...] = (1023, 1537, 127)
_WORKER_SCRIPT_PATH = Path(__file__).resolve().with_name("_worker.py")
DTYPE_TOLERANCES: dict[str, dict[str, tuple[float, float]]] = {
    "default": {"fp32": (1e-5, 1e-4), "fp16": (1e-2, 1e-2), "bf16": (2e-2, 2e-2)},
    "gemm": {"fp32": (1e-4, 1e-3), "fp16": (2e-2, 2e-2), "bf16": (3e-2, 3e-2)},
    "gemv": {"fp32": (1e-4, 1e-3), "fp16": (2e-2, 2e-2), "bf16": (3e-2, 3e-2)},
    "causal_attn": {"fp32": (1e-4, 1e-3), "fp16": (2e-2, 2e-2), "bf16": (3e-2, 3e-2)},
    "softmax": {"fp32": (1e-5, 1e-4), "fp16": (5e-4, 1e-2), "bf16": (1e-3, 2e-2)},
    "rmsnorm": {"fp32": (1e-5, 1e-4), "fp16": (1e-2, 1e-2), "bf16": (2e-2, 2e-2)},
    "layernorm": {"fp32": (1e-5, 1e-4), "fp16": (1e-2, 1e-2), "bf16": (2e-2, 2e-2)},
    "topk8": {"fp32": (1e-5, 1e-4), "fp16": (5e-3, 1e-2), "bf16": (1e-2, 2e-2)},
    "quantize_g64": {"fp32": (1e-5, 1e-4), "fp16": (5e-4, 1e-2), "bf16": (1e-3, 2e-2)},
}
_SAFE_CHILD_ENV_KEYS = (
    "PATH",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_HOME",
    "CUDA_PATH",
    "LD_LIBRARY_PATH",
    "TRITON_CACHE_DIR",
    "TMPDIR",
    "HOME",
)
_DOCKER_FORWARD_ENV_KEYS = ("PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE")
_CPU_TIMED_N_REPS = 20
_GPU_TIMED_N_REPS = 8
_GPU_MAX_BRACKET_CYCLES = 256
_GPU_TARGET_BRACKET_US = 3000.0
_GPU_DISTINCT_CYCLE_POOL_BYTES = 128 * 1024 * 1024
_INT_DTYPES = frozenset({"int8", "int4", "int32", "int64"})
_TRUSTED_NOOP_KERNEL_SOURCE = (
    "REPLACED_COUNT = 1\ndef run_kernel(*inputs, **kwargs):\n    return inputs[0]\n"
)


class CorrectnessGateError(RuntimeError):
    """Raised whenever latency or promotion is requested for an unverified kernel."""


@dataclass(frozen=True)
class KnobSpec:
    name: str
    kind: str = "int"
    allowed_values: tuple[Any, ...] = ()
    min_value: float | None = None
    max_value: float | None = None

    def validate(self, value: Any) -> str | None:
        if self.kind == "bool" and not isinstance(value, bool):
            return f"knob {self.name!r} must be bool"
        if self.kind == "int" and (not isinstance(value, int) or isinstance(value, bool)):
            return f"knob {self.name!r} must be int"
        if self.kind == "float" and (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
        ):
            return f"knob {self.name!r} must be finite float"
        if self.kind == "str" and (not isinstance(value, str) or not value.strip()):
            return f"knob {self.name!r} must be non-empty str"
        if self.kind not in {"bool", "int", "float", "str"}:
            return f"knob {self.name!r} has unsupported spec kind {self.kind!r}"
        if self.allowed_values and value not in self.allowed_values:
            return f"knob {self.name!r}={value!r} not in allowed {self.allowed_values!r}"
        if self.min_value is not None and float(value) < self.min_value:
            return f"knob {self.name!r}={value!r} < min {self.min_value}"
        if self.max_value is not None and float(value) > self.max_value:
            return f"knob {self.name!r}={value!r} > max {self.max_value}"
        return None


def validate_knobs(
    knobs: Mapping[str, Any] | None, allowed_knobs: Mapping[str, KnobSpec] | None = None
) -> tuple[bool, list[str]]:
    if not knobs:
        return True, []
    if not isinstance(knobs, Mapping):
        return False, ["knobs must be a mapping"]
    if allowed_knobs is None:
        return False, [f"unknown knob(s) provided with empty allowlist: {sorted(knobs)}"]
    errs = [
        f"unknown knob {k!r}"
        if (not isinstance(k, str) or k not in allowed_knobs)
        else allowed_knobs[k].validate(v)
        for k, v in sorted(knobs.items())
    ]
    errs_clean = [e for e in errs if e is not None]
    return (not errs_clean), errs_clean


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
        d = asdict(self)
        d["physical_floor"] = self.physical_floor.as_dict() if self.physical_floor else None
        return d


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
    backend: str = "python_array"
    device: str = "cpu"
    stages: list[StageResult] = field(default_factory=list)
    negative_control_passed: bool = False
    timing: TimingResult | None = None
    error_class: str = ""
    error_message: str = ""
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    def require_latency_us(self) -> float:
        if not self.correct or self.status != "PASS":
            raise CorrectnessGateError(
                (
                    f"Refusing latency for non-passing candidate (status={self.status!r}, err="
                    f"{self.error_class!r})."
                )
            )
        if self.timing is None or not self.timing.valid or self.timing.candidate_us is None:
            raise CorrectnessGateError(
                (
                    "Refusing invalid timing (reason="
                    f"{self.timing.reason if self.timing else 'none'!r})."
                )
            )
        return float(self.timing.candidate_us)

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["stages"] = [s.as_dict() for s in self.stages]
        d["timing"] = self.timing.as_dict() if self.timing else None
        return d


def cast_nested_to_dtype(data: Any, dtype: str) -> Any:
    return (
        [cast_nested_to_dtype(x, dtype) for x in data]
        if isinstance(data, (list, tuple))
        else cast_value_to_dtype(data, dtype)
    )


def generate_deterministic_input(size: int, *, seed: int, case: str = "standard") -> list[float]:
    return gen_det_floats(size, seed, case)


def get_tolerances(op_family: str, dtype: str) -> tuple[float, float]:
    dt = _normalize_dtype_tag(dtype)
    return DTYPE_TOLERANCES.get(op_family, DTYPE_TOLERANCES["default"]).get(
        dt, DTYPE_TOLERANCES["default"].get(dt, (1e-2, 1e-2))
    )


def read_binary_f64(path: Path) -> list[float]:
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"truncated binary buffer {path}")
    (count,) = struct.unpack("<Q", raw[:8])
    if len(raw) != 8 + count * 8:
        raise ValueError(
            f"binary buffer length mismatch in {path}: expected {8 + count * 8}, got {len(raw)}"
        )
    buf = array.array("d")
    buf.frombytes(raw[8:])
    if sys.byteorder != "little":
        buf.byteswap()
    return list(buf)


def _shape_of_nested(obj: Any) -> tuple[int, ...]:
    return (
        ((0,) if not obj else (len(obj), *_shape_of_nested(obj[0])))
        if isinstance(obj, (list, tuple))
        else ()
    )


def _flatten_nested(obj: Any) -> list[float]:
    if isinstance(obj, (list, tuple)):
        return [v for item in obj for v in _flatten_nested(item)]
    return [float(obj)]


def compare_buffers_strict(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    atol: float,
    rtol: float,
    require_signal_margin: bool = True,
) -> tuple[bool, float, float, float | None, str, str]:
    if len(reference) != len(candidate):
        return (
            False,
            math.inf,
            math.inf,
            None,
            "shape_mismatch",
            f"expected {len(reference)} elements, got {len(candidate)}",
        )
    if not reference:
        return True, 0.0, 0.0, None, "", "empty buffer"
    max_abs = max_rel = max_mag = 0.0
    worst = -1
    for i, (rv, cv) in enumerate(zip(reference, candidate, strict=True)):
        r = float(rv)
        c = float(cv)
        if math.isfinite(r):
            if not math.isfinite(c):
                return (
                    False,
                    math.inf,
                    math.inf,
                    None,
                    "non_finite_output",
                    f"non-finite {c!r} at {i} where ref={r!r}",
                )
            mag = abs(r)
            ae = abs(c - r)
            max_mag = max(max_mag, mag)
            max_abs = max(max_abs, ae)
            max_rel = max(max_rel, ae / max(mag, 1e-12))
            if ae > atol + rtol * mag and worst == -1:
                worst = i
        elif math.isnan(r) != math.isnan(c) or (
            math.isinf(r) and (not math.isinf(c) or (r > 0) != (c > 0))
        ):
            return (
                False,
                math.inf,
                math.inf,
                None,
                "non_finite_mismatch",
                f"non-finite mismatch at {i}",
            )
    eff_tol = atol + rtol * max_mag
    margin = (max_mag / eff_tol) if (eff_tol > 0.0 and max_mag > 0.0) else None
    if worst != -1:
        return (
            False,
            max_abs,
            max_rel,
            margin,
            "numerical_mismatch",
            f"index {worst} exceeded tol (max_abs={max_abs:.6g})",
        )
    if require_signal_margin and max_mag > 0.0 and margin is not None and margin < 1.0:
        return (
            False,
            max_abs,
            max_rel,
            margin,
            "insufficient_signal_margin",
            f"margin {margin:.4f}x < 1.0x",
        )
    return True, max_abs, max_rel, margin, "", "ok"


def _docker_gpu_available(docker_image: str) -> bool:
    dbin = shutil.which("docker")
    if not dbin:
        return False
    try:
        info = subprocess.run(
            [dbin, "info", "--format", "{{.Runtimes}}"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if info.returncode != 0 or "nvidia" not in (info.stdout or "").lower():
            return False
        return (
            subprocess.run(
                [dbin, "image", "inspect", docker_image],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def resolve_isolation_mode(
    requested: str = "auto",
    *,
    docker_image: str = "pytorch/pytorch:latest",
    backend: str | None = None,
) -> str:
    del backend
    mode = (requested or "auto").strip().lower()
    if mode in (ISOLATION_SUBPROCESS_LOCAL, "local"):
        return ISOLATION_SUBPROCESS_LOCAL
    if mode in (ISOLATION_DOCKER_GPU, "docker"):
        if not _docker_gpu_available(docker_image):
            raise RuntimeError(
                (
                    f"isolation={requested!r} requested docker_gpu, but Docker/NVIDIA/"
                    f"{docker_image!r} is unavailable."
                )
            )
        return ISOLATION_DOCKER_GPU
    if mode == "auto":
        return (
            ISOLATION_DOCKER_GPU
            if _docker_gpu_available(docker_image)
            else ISOLATION_SUBPROCESS_LOCAL
        )
    raise ValueError(f"Unsupported isolation mode {requested!r}.")


def _scrubbed_child_env(
    *, include_repo_pythonpath: bool = False, extra_keys: Sequence[str] = ()
) -> dict[str, str]:
    env = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
    for k in (*_SAFE_CHILD_ENV_KEYS, *extra_keys):
        v = os.environ.get(k)
        if v is not None:
            env[k] = v
    if include_repo_pythonpath:
        rr = str(Path(__file__).resolve().parents[2])
        old = os.environ.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{rr}{os.pathsep}{old}" if old else rr
    return env


def build_docker_run_cmd(
    *,
    container_name: str,
    work_dir: Path,
    script_path: Path,
    job_path: Path,
    docker_image: str = "pytorch/pytorch:latest",
    gpu_device: int | str | None = None,
    scrubbed_env: Mapping[str, str] | None = None,
) -> list[str]:
    env_map = dict(scrubbed_env) if scrubbed_env is not None else _scrubbed_child_env()
    raw_dev = (
        str(gpu_device).strip()
        if (gpu_device is not None and str(gpu_device).strip())
        else str(env_map.get("CUDA_VISIBLE_DEVICES") or "").strip()
    )
    parts = [p.strip() for p in raw_dev.split(",") if p.strip()]
    gpu_arg = (
        "all"
        if not parts
        else (f'"device={",".join(parts)}"' if len(parts) > 1 else f"device={parts[0]}")
    )
    cmd = [
        "docker",
        "run",
        "-i",
        "--rm",
        "--name",
        container_name,
        "--network=none",
        "--read-only",
        "--gpus",
        gpu_arg,
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--tmpfs",
        "/tmp:rw,size=256m",
        "--tmpfs",
        "/tmp/triton_cache:rw,size=256m",
        "-e",
        "TRITON_CACHE_DIR=/tmp/triton_cache",
        "-e",
        "TMPDIR=/tmp",
    ]
    for k in _DOCKER_FORWARD_ENV_KEYS:
        v = env_map.get(k)
        if v is not None:
            cmd.extend(["-e", f"{k}={v}"])
    cmd.extend(
        [
            "-v",
            f"{work_dir}:{work_dir}:rw",
            docker_image,
            "python3",
            "-P",
            str(script_path),
            str(job_path),
        ]
    )
    return cmd


class _WorkerSession:
    """Line-protocol subprocess controller shared by CPU/CUDA and MLX isolated workers."""

    def __init__(
        self,
        *,
        job_payload: Mapping[str, Any],
        work_dir: Path,
        role: str,
        isolation_mode: str = ISOLATION_SUBPROCESS_LOCAL,
        timeout_s: float = 60.0,
        worker_module: str | None = None,
        docker_image: str = "pytorch/pytorch:latest",
        gpu_device: int | str | None = None,
        log_dir: Path | None = None,
        extra_env_keys: Sequence[str] = (),
    ) -> None:
        self._role = role
        self._timeout_s = float(timeout_s)
        self._container_name = None
        self._buf = bytearray()
        self._closed = False
        s_root = log_dir if log_dir is not None else work_dir
        s_root.mkdir(parents=True, exist_ok=True)
        self._stderr_path = s_root / f"_{role}_stderr.log"
        self._stderr_fh = self._stderr_path.open("wb")
        job_path = work_dir / f"_{role}_job.json"
        job_path.write_text(json.dumps(dict(job_payload)), encoding="utf-8")
        env = _scrubbed_child_env(
            include_repo_pythonpath=bool(worker_module), extra_keys=extra_env_keys
        )
        if worker_module:
            cmd = [sys.executable, "-P", "-m", worker_module, str(job_path)]
        else:
            sp = work_dir / f"_{role}_worker.py"
            shutil.copyfile(_WORKER_SCRIPT_PATH, sp)
            if isolation_mode == ISOLATION_DOCKER_GPU:
                self._container_name = f"actuator-kver-{role}-{os.getpid()}-{uuid.uuid4().hex[:10]}"
                cmd = build_docker_run_cmd(
                    container_name=self._container_name,
                    work_dir=work_dir,
                    script_path=sp,
                    job_path=job_path,
                    docker_image=docker_image,
                    gpu_device=gpu_device,
                    scrubbed_env=env,
                )
            elif isolation_mode == ISOLATION_SUBPROCESS_LOCAL:
                cmd = [sys.executable, "-P", str(sp), str(job_path)]
            else:
                self._stderr_fh.close()
                raise ValueError(f"Unsupported isolation_mode {isolation_mode!r}.")
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_fh,
            env=env,
            start_new_session=True,
        )

    def stderr_text(self) -> str:
        try:
            self._stderr_fh.flush()
            return (
                self._stderr_path.read_bytes()[-4096:].decode("utf-8", errors="replace")
                if self._stderr_path.is_file()
                else ""
            )
        except OSError:
            return ""

    def _read_line(self, deadline: float) -> tuple[bool, dict[str, Any]]:
        assert self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                txt = bytes(self._buf[:nl]).decode("utf-8", errors="replace").strip()
                del self._buf[: nl + 1]
                if not txt:
                    continue
                try:
                    parsed = json.loads(txt)
                except json.JSONDecodeError as exc:
                    return False, {
                        "error_class": "protocol_violation",
                        "error_message": f"{self._role}: invalid JSON: {exc}",
                    }
                return (
                    (True, parsed)
                    if isinstance(parsed, dict)
                    else (
                        False,
                        {
                            "error_class": "protocol_violation",
                            "error_message": f"{self._role}: expected JSON object",
                        },
                    )
                )
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                self.kill()
                return False, {
                    "error_class": "timeout",
                    "error_message": f"{self._role}: timed out after {self._timeout_s}s",
                }
            if not select.select([fd], [], [], min(rem, 0.5))[0]:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                return False, {
                    "error_class": "worker_crash",
                    "error_message": (
                        f"{self._role}: worker exited (code={self._proc.poll()}): "
                        f"{self.stderr_text()}"
                    ),
                }
            self._buf.extend(chunk)

    def wait_ready(self, deadline: float) -> tuple[bool, dict[str, Any]]:
        ok, msg = self._read_line(deadline)
        if not ok or msg.get("event") != "ready":
            return False, msg if not ok else {
                "error_class": "protocol_violation",
                "error_message": f"{self._role}: expected ready, got {msg.get('event')!r}",
            }
        return True, msg

    def request(
        self, payload: Mapping[str, Any], *, expected_event: str, deadline: float
    ) -> tuple[bool, dict[str, Any], float]:
        assert self._proc.stdin is not None
        req_id = uuid.uuid4().hex[:16]
        cid = str(payload.get("case_id") or "")
        t0 = time.perf_counter_ns()
        try:
            self._proc.stdin.write(
                (json.dumps({**payload, "req_id": req_id}, separators=(",", ":")) + "\n").encode(
                    "utf-8"
                )
            )
            self._proc.stdin.flush()
        except OSError as exc:
            return (
                False,
                {
                    "error_class": "worker_crash",
                    "error_message": f"{self._role}: stdin failed: {exc}",
                },
                (time.perf_counter_ns() - t0) / 1000.0,
            )
        ok, msg = self._read_line(deadline)
        elap = (time.perf_counter_ns() - t0) / 1000.0
        if not ok:
            return False, msg, elap
        if (
            msg.get("event") != expected_event
            or msg.get("req_id") != req_id
            or (cid and msg.get("case_id", cid) != cid)
        ):
            return (
                False,
                {
                    "error_class": "protocol_violation",
                    "error_message": f"{self._role}: unexpected reply {msg!r}",
                },
                elap,
            )
        return (True, msg, elap) if msg.get("ok") else (False, msg, elap)

    def kill(self) -> None:
        if self._container_name is not None:
            try:
                subprocess.run(
                    ["docker", "kill", self._container_name],
                    capture_output=True,
                    timeout=5.0,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
        if self._proc.poll() is None:
            try:
                os.killpg(self._proc.pid, signal.SIGKILL)
            except OSError:
                self._proc.kill()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdin is not None and self._proc.poll() is None:
                try:
                    self._proc.stdin.write(b'{"cmd":"quit"}\n')
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
                except OSError:
                    pass
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.kill()
        finally:
            for s in (self._proc.stdout, self._stderr_fh):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass

    def __enter__(self) -> _WorkerSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _build_stage_cases(
    *, quick: bool, base_seed: int, timed_rounds: int = 5, num_inputs: int = 1
) -> tuple[list[dict[str, Any]], list[str]]:
    mk = lambda stg, cid, dt, sz, sd, reg="standard", reps=1, tm=False: {
        "stage": stg,
        "case_id": cid,
        "dtype": dt,
        "input_specs": [((sz,), dt) for _ in range(num_inputs)],
        "seed": sd,
        "regime": reg,
        "repeats": reps,
        "num_outputs": 1,
        "timed": tm,
    }
    cases = [mk("smoke", "smoke_0", "fp32", 32, base_seed + 1)]
    skipped = (
        ["shape_dtype_sweep", "adversarial_stability", "determinism", "edge_shapes"]
        if quick
        else []
    )
    if not quick:
        idx = 0
        for dt in ("fp16", "bf16", "fp32"):
            for sz in (64, 128):
                cases.append(
                    mk("shape_dtype_sweep", f"sweep_{dt}_{sz}_{idx}", dt, sz, base_seed + 100 + idx)
                )
                idx += 1
        cases.extend(
            mk("adversarial_stability", f"adv_{r}", "fp32", 64, base_seed + 200 + i, r)
            for i, r in enumerate(ADVERSARIAL_CASES)
        )
        cases.append(mk("determinism", "det_0", "fp32", 64, base_seed + 300, "standard", 3))
        cases.extend(
            mk("edge_shapes", f"edge_{p}", "fp16", p, base_seed + 400 + i)
            for i, p in enumerate(EDGE_PRIME_SHAPES)
        )
    cases.extend(
        mk("timed", f"timed_fresh_{i}", "fp16", 128, base_seed + 9001 + i * 1009, tm=True)
        for i in range(max(1, int(timed_rounds)))
    )
    return cases, skipped


def _wire_specs(case_doc: Mapping[str, Any]) -> list[list[Any]]:
    return [
        [[int(d) for d in shp], _normalize_dtype_tag(dt)] for shp, dt in case_doc["input_specs"]
    ]


def _fail_receipt(
    ctx: Mapping[str, Any], err_cls: str, err_msg: str, **kw: Any
) -> VerificationReceipt:
    return VerificationReceipt(
        status=kw.get("status", "FAIL"),
        correct=False,
        compiled=kw.get("compiled", False),
        isolation_mode=ctx["isolation_mode"],
        worker_tier="tier_0",
        replaced_count=kw.get("replaced", 0),
        known_knobs_only=kw.get("known_knobs", True),
        op_family=ctx["op_family"],
        kernel_sha256=ctx["cand_sha"],
        backend=ctx["backend"],
        device=ctx["device"],
        stages=kw.get("stages") or [],
        negative_control_passed=ctx["neg_ok"],
        timing=kw.get("timing"),
        error_class=err_cls,
        error_message=err_msg,
        raw_metadata={
            "stderr": kw.get("stderr", ""),
            "parent_wall_us": round((time.perf_counter_ns() - ctx["t0"]) / 1000.0, 3),
        },
    )


def _dump_and_archive(
    worker: _WorkerSession,
    exch_dir: Path,
    out_dir: Path,
    cid: str,
    num_out: int,
    tag: str,
    out_ext: str,
    n_reps: int,
    deadline: float,
) -> tuple[bool, list[list[str]], list[list[Any]], dict[str, Any]]:
    call_dir = exch_dir / f"dump_{uuid.uuid4().hex[:12]}"
    call_dir.mkdir(parents=True, exist_ok=True)
    try:
        rep_paths = [
            [str(call_dir / f"r{r}_o{o}{out_ext}") for o in range(num_out)] for r in range(n_reps)
        ]
        ok_d, dm, _ = worker.request(
            {
                "cmd": "dump_output",
                "case_id": cid,
                "rep_output_paths": rep_paths,
                "num_outputs": num_out,
            },
            expected_event="dump_done",
            deadline=deadline,
        )
        if not ok_d:
            return False, [], [], dm
        rsh = dm.get("rep_shapes")
        if not isinstance(rsh, list) or len(rsh) != n_reps:
            return (
                False,
                [],
                [],
                {
                    "error_class": "protocol_violation",
                    "error_message": f"dump_output shape count mismatch for {cid}",
                },
            )
        res_call = call_dir.resolve()
        archived = []
        for r, grp in enumerate(rep_paths):
            row = []
            for o, rp in enumerate(grp):
                op = Path(rp)
                if not op.is_file() or op.is_symlink() or not op.resolve().is_relative_to(res_call):
                    return (
                        False,
                        [],
                        [],
                        {
                            "error_class": "invalid_output_path",
                            "error_message": f"invalid output path for {cid}[{r},{o}]",
                        },
                    )
                dp = out_dir / f"out_{cid}_{tag}_r{r}_o{o}{out_ext}"
                shutil.copyfile(op, dp)
                row.append(str(dp))
            archived.append(row)
        return True, archived, [list(s) for s in rsh], dm
    finally:
        shutil.rmtree(call_dir, ignore_errors=True)


def _run_batch_rpc(
    worker: _WorkerSession,
    backend: str,
    case_doc: Mapping[str, Any],
    *,
    seed: int,
    n_reps: int,
    timed: bool,
    k_cycles: int,
    check_cycle: int,
    deadline: float,
    num_out_override: int | None = None,
) -> tuple[bool, float, dict[str, Any]]:
    cid = str(case_doc["case_id"])
    n_out = int(
        num_out_override if num_out_override is not None else case_doc.get("num_outputs", 1)
    )
    req = {
        "case_id": cid,
        "input_specs": _wire_specs(case_doc),
        "input_kinds": list(case_doc["input_kinds"]),
        "slot_upper": case_doc.get("slot_upper"),
        "regime": str(case_doc.get("regime") or "standard"),
        "seed": int(seed),
        "n_reps": int(n_reps),
        "num_outputs": n_out,
    }
    if backend == "python_array" and timed:
        ok_p, pm, _ = worker.request(
            {"cmd": "prepare_batch", **req}, expected_event="prepared", deadline=deadline
        )
        if not ok_p:
            return False, 0.0, pm
        ok_b, bm, tu = worker.request(
            {"cmd": "exec_prepared", "case_id": cid, "num_outputs": n_out},
            expected_event="batch_done",
            deadline=deadline,
        )
        return ok_b, float(tu), bm
    ok_b, bm, tu = worker.request(
        {
            "cmd": "run_batch",
            **req,
            "timed": bool(timed),
            "k_cycles": int(k_cycles),
            "check_cycle": int(check_cycle),
        },
        expected_event="batch_done",
        deadline=deadline,
    )
    return ok_b, float(tu), bm


def _compute_gpu_k_cycles(
    case_doc: Mapping[str, Any], n_reps: int, base_est_us: float, baseline_us: float | None
) -> int:
    rep_b = sum(
        int(
            math.ceil(
                math.prod(int(d) for d in shp)
                * DTYPE_ITEMSIZE_BYTES.get(_normalize_dtype_tag(dt), 4.0)
            )
        )
        for shp, dt in case_doc["input_specs"]
    )
    max_d = max(1, _GPU_DISTINCT_CYCLE_POOL_BYTES // max(1, max(1, rep_b) * n_reps))
    est = (
        base_est_us
        if base_est_us > 0.0
        else (float(baseline_us) if baseline_us and baseline_us > 0.0 else 0.0)
    )
    return (
        max(
            1,
            min(
                _GPU_MAX_BRACKET_CYCLES,
                max_d,
                int(math.ceil(_GPU_TARGET_BRACKET_US / max(float(n_reps) * max(est, 0.5), 1.0))),
            ),
        )
        if est > 0.0
        else 1
    )


def _run_interleaved_timed(
    ctx: Mapping[str, Any],
    cw: _WorkerSession,
    dirs: Mapping[str, Path],
    cases_split: tuple[list[dict[str, Any]], list[dict[str, Any]]],
    state: dict[str, Any],
    cfg: Mapping[str, Any],
) -> tuple[VerificationReceipt | None, bool]:
    backend = ctx["backend"]
    iso = ctx["isolation_mode"]
    timeout_s = ctx["timeout_s"]
    deadline = cfg["deadline"]
    non_timed, timed_list = cases_split
    n_reps = cfg["n_reps"]
    out_ext = cfg["out_ext"]
    replaced = state["replaced"]
    b_src = cfg["baseline_source"]
    b_us = cfg["baseline_us"]
    bw = None
    btmp = None
    interleaved = False
    base_ok = True
    try:
        if b_us is None and isinstance(b_src, str) and b_src.strip():
            btmp = tempfile.TemporaryDirectory(prefix="actuator-kver-base-")
            bw = _WorkerSession(
                job_payload={
                    "backend": backend,
                    "source": b_src,
                    "entrypoint": cfg["entrypoint"],
                    "knobs": {},
                    "cpu_limit_s": int(max(5, timeout_s)),
                },
                work_dir=Path(btmp.name),
                log_dir=dirs["logs"],
                role="baseline",
                isolation_mode=iso,
                timeout_s=timeout_s,
                gpu_device=cfg["gpu_device"],
            )
            ok_br, br = bw.wait_ready(deadline)
            if ok_br and br.get("compiled"):
                interleaved = True
            else:
                bw.close()
                bw = None
        if backend == "python_array" and bw is not None and non_timed:
            _run_batch_rpc(
                bw,
                backend,
                non_timed[0],
                seed=secrets.randbits(63),
                n_reps=1,
                timed=False,
                k_cycles=1,
                check_cycle=0,
                deadline=deadline,
            )

        k_by_shape = {}
        r_idx = 0
        for case in timed_list:
            cid = str(case["case_id"])
            reps = int(case.get("repeats", 1))
            skey = json.dumps(
                [_wire_specs(case), str(case.get("regime") or "standard")], separators=(",", ":")
            )
            if skey not in k_by_shape:
                if backend == "cuda_torch":
                    w_req = {
                        "cmd": "warmup_kernel",
                        "case_id": cid,
                        "input_specs": _wire_specs(case),
                        "input_kinds": list(case["input_kinds"]),
                        "slot_upper": case.get("slot_upper"),
                        "regime": str(case.get("regime") or "standard"),
                        "clock_ms": 150.0,
                    }
                    b_est = 0.0
                    if bw is not None and base_ok:
                        ok_bw, bwm, _ = bw.request(
                            {**w_req, "seed": secrets.randbits(63)},
                            expected_event="warmup_done",
                            deadline=deadline,
                        )
                        b_est, base_ok = (
                            (float(bwm.get("est_us") or 0.0), True) if ok_bw else (0.0, False)
                        )
                    ok_cw, cwm, _ = cw.request(
                        {**w_req, "seed": secrets.randbits(63)},
                        expected_event="warmup_done",
                        deadline=deadline,
                    )
                    if not ok_cw:
                        return _fail_receipt(
                            ctx,
                            str(cwm.get("error_class") or "runtime_error"),
                            str(cwm.get("error_message") or cw.stderr_text()),
                            compiled=True,
                            replaced=replaced,
                            stderr=cw.stderr_text(),
                        ), interleaved
                    k_by_shape[skey] = _compute_gpu_k_cycles(case, n_reps, b_est, b_us)
                else:
                    k_by_shape[skey] = 1
                    if bw is not None and base_ok:
                        _run_batch_rpc(
                            bw,
                            backend,
                            case,
                            seed=secrets.randbits(63),
                            n_reps=1,
                            timed=False,
                            k_cycles=1,
                            check_cycle=0,
                            deadline=deadline,
                        )

            kc = k_by_shape[skey]
            recs = []
            for rep in range(reps):
                r_seed = secrets.randbits(63)
                chk = secrets.randbelow(kc) if kc > 1 else 0
                order = (
                    ("base", "cand")
                    if (bw is not None and base_ok and r_idx % 2 == 1)
                    else ("cand", "base")
                )
                ok_cd = True
                tc_us = 0.0
                cm = {}
                b_entry = None
                for who in order:
                    if who == "base":
                        if bw is None or not base_ok or not ok_cd:
                            continue
                        if backend == "cuda_torch" and r_idx > 0 and order[0] == "base":
                            bw.request(
                                {"cmd": "lock_clock", "case_id": cid, "clock_ms": 15.0},
                                expected_event="lock_done",
                                deadline=deadline,
                            )
                        ok_bd, tb_us, bm = _run_batch_rpc(
                            bw,
                            backend,
                            case,
                            seed=r_seed,
                            n_reps=n_reps,
                            timed=True,
                            k_cycles=kc,
                            check_cycle=0,
                            deadline=deadline,
                        )
                        if ok_bd:
                            b_entry = {
                                "case_id": cid,
                                "n_reps": n_reps,
                                "t_base_us": tb_us,
                                "event_median_us": bm.get("event_median_us"),
                                "event_total_us": bm.get("event_total_us"),
                                "k_cycles": int(bm.get("k_cycles") or kc),
                            }
                        else:
                            base_ok = False
                    else:
                        if backend == "cuda_torch" and r_idx > 0 and order[0] == "cand":
                            cw.request(
                                {"cmd": "lock_clock", "case_id": cid, "clock_ms": 15.0},
                                expected_event="lock_done",
                                deadline=deadline,
                            )
                        ok_cd, tc_us, cm = _run_batch_rpc(
                            cw,
                            backend,
                            case,
                            seed=r_seed,
                            n_reps=n_reps,
                            timed=True,
                            k_cycles=kc,
                            check_cycle=chk,
                            deadline=deadline,
                        )
                if ok_cd:
                    ok_dp, rp, rs, dp_err = _dump_and_archive(
                        cw,
                        dirs["exch"],
                        dirs["out"],
                        cid,
                        int(case.get("num_outputs", 1)),
                        f"t{rep}",
                        out_ext,
                        n_reps,
                        deadline,
                    )
                    if not ok_dp:
                        ok_cd = False
                        cm = dp_err
                    else:
                        recs.extend(
                            {"paths": rp[i], "shapes": rs[i], "seed": _mix64_seed(r_seed, i)}
                            for i in range(n_reps)
                        )
                if not ok_cd:
                    return _fail_receipt(
                        ctx,
                        str(cm.get("error_class") or "runtime_error"),
                        str(cm.get("error_message") or cw.stderr_text()),
                        compiled=True,
                        replaced=replaced,
                        stderr=cw.stderr_text(),
                    ), interleaved
                state["cand_meta"].append(
                    {
                        "case": case,
                        "case_id": cid,
                        "seed": r_seed,
                        "n_reps": n_reps,
                        "t_cand_us": tc_us,
                        "event_median_us": cm.get("event_median_us"),
                        "event_total_us": cm.get("event_total_us"),
                        "k_cycles": int(cm.get("k_cycles") or kc),
                        "l2_flushed": bool(cm.get("l2_flushed")),
                        "fresh_inputs_per_cycle": bool(cm.get("fresh_inputs_per_cycle")),
                    }
                )
                if b_entry is not None:
                    state["base_meta"].append(b_entry)
                r_idx += 1
            state["child_outputs"][cid] = recs
        if not base_ok:
            state["base_meta"].clear()
        return None, interleaved
    finally:
        if bw is not None:
            bw.close()
        if btmp is not None:
            btmp.cleanup()


def _run_candidate_phase(
    ctx: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    dirs: Mapping[str, Path],
    cfg: Mapping[str, Any],
) -> tuple[VerificationReceipt | None, dict[str, Any]]:
    backend = ctx["backend"]
    iso = ctx["isolation_mode"]
    timeout_s = ctx["timeout_s"]
    deadline = cfg["deadline"]
    non_timed = [dict(c) for c in cases if not c.get("timed")]
    timed_list = [dict(c) for c in cases if c.get("timed")]
    state: dict[str, Any] = {"child_outputs": {}, "cand_meta": [], "base_meta": [], "replaced": 0}
    interleaved = False
    with tempfile.TemporaryDirectory(prefix="actuator-kver-cand-") as ctmp:
        exch = Path(ctmp)
        with _WorkerSession(
            job_payload={
                "backend": backend,
                "source": cfg["candidate_source"],
                "entrypoint": cfg["entrypoint"],
                "knobs": dict(cfg["knobs"]),
                "cpu_limit_s": int(max(5, timeout_s)),
            },
            work_dir=exch,
            log_dir=dirs["logs"],
            role="candidate",
            isolation_mode=iso,
            timeout_s=timeout_s,
            gpu_device=cfg["gpu_device"],
        ) as cw:
            ok_r, rm = cw.wait_ready(deadline)
            if rm.get("device"):
                ctx = {**ctx, "device": str(rm["device"])}
            if not ok_r or not rm.get("compiled"):
                return _fail_receipt(
                    ctx,
                    str(rm.get("error_class") or "compile_error"),
                    str(rm.get("error_message") or cw.stderr_text()),
                    compiled=bool(rm.get("compiled")),
                    replaced=int(rm.get("replaced_count", 0) or 0),
                    stderr=cw.stderr_text(),
                ), {}
            replaced = int(rm.get("replaced_count", 0) or 0)
            if replaced <= 0:
                return _fail_receipt(
                    ctx,
                    "zero_replacements",
                    "candidate reported replaced_count == 0",
                    compiled=True,
                    replaced=replaced,
                    stderr=cw.stderr_text(),
                ), {}
            state["replaced"] = replaced
            for case in non_timed:
                cid = str(case["case_id"])
                reps = int(case.get("repeats", 1))
                n_out = int(case.get("num_outputs", 1))
                c_seed = secrets.randbits(63)
                recs = []
                for r in range(reps):
                    ok_b, _, bm = _run_batch_rpc(
                        cw,
                        backend,
                        case,
                        seed=c_seed,
                        n_reps=1,
                        timed=False,
                        k_cycles=1,
                        check_cycle=0,
                        deadline=deadline,
                    )
                    if not ok_b:
                        return _fail_receipt(
                            ctx,
                            str(bm.get("error_class") or "runtime_error"),
                            str(bm.get("error_message") or cw.stderr_text()),
                            compiled=True,
                            replaced=replaced,
                            stderr=cw.stderr_text(),
                        ), {}
                    ok_d, r_paths, r_shps, derr = _dump_and_archive(
                        cw, exch, dirs["out"], cid, n_out, f"r{r}", cfg["out_ext"], 1, deadline
                    )
                    if not ok_d:
                        return _fail_receipt(
                            ctx,
                            str(derr.get("error_class") or "runtime_error"),
                            str(derr.get("error_message") or cw.stderr_text()),
                            compiled=True,
                            replaced=replaced,
                            stderr=cw.stderr_text(),
                        ), {}
                    recs.append({"paths": r_paths[0], "shapes": r_shps[0], "seed": c_seed})
                state["child_outputs"][cid] = recs
            if timed_list:
                err_rec, interleaved = _run_interleaved_timed(
                    ctx, cw, {**dirs, "exch": exch}, (non_timed, timed_list), state, cfg
                )
                if err_rec is not None:
                    return err_rec, {}
            stderr_txt = cw.stderr_text()
    return None, {
        **state,
        "device": ctx["device"],
        "interleaved": interleaved,
        "stderr": stderr_txt,
    }


def _check_cuda_case(
    trusted: _WorkerSession,
    case_doc: Mapping[str, Any],
    rep_records: Sequence[Mapping[str, Any]],
    res_out: Path,
    op_family: str,
    check_det: bool,
    deadline: float,
) -> tuple[bool, float, float, float | None, float, float, str, str, int]:
    cid = str(case_doc["case_id"])
    n_out = int(case_doc.get("num_outputs", 1))
    atol, rtol = get_tolerances(op_family, str(case_doc["dtype"]))
    out_dts = list(case_doc.get("output_dtypes") or [str(case_doc["dtype"])] * n_out)
    max_a = max_r = 0.0
    min_m: float | None = None
    first_paths = None
    c_bytes = 0
    for r_i, rec in enumerate(rep_records):
        paths = list(rec.get("paths") or [])
        if len(paths) != n_out:
            return (
                False,
                max_a,
                max_r,
                min_m,
                atol,
                rtol,
                "output_count_mismatch",
                f"{cid}: expected {n_out}",
                c_bytes,
            )
        for oi, ps in enumerate(paths):
            op = Path(ps)
            if not op.is_file() or op.is_symlink() or not op.resolve().is_relative_to(res_out):
                return (
                    False,
                    max_a,
                    max_r,
                    min_m,
                    atol,
                    rtol,
                    "invalid_output_path",
                    f"invalid path {cid}[{oi}]",
                    c_bytes,
                )
        ok_v, vm, _ = trusted.request(
            {
                "cmd": "verify_case",
                "case_id": cid,
                "dtype": case_doc["dtype"],
                "input_specs": _wire_specs(case_doc),
                "input_kinds": list(case_doc["input_kinds"]),
                "slot_upper": case_doc.get("slot_upper"),
                "seed": int(rec["seed"]),
                "regime": str(case_doc.get("regime") or "standard"),
                "num_outputs": n_out,
                "output_dtypes": out_dts,
                "cand_paths": paths,
                "prev_cand_paths": first_paths if (check_det and r_i > 0) else None,
                "atol": atol,
                "rtol": rtol,
            },
            expected_event="verify_done",
            deadline=deadline,
        )
        if not ok_v:
            return (
                False,
                max_a,
                max_r,
                min_m,
                atol,
                rtol,
                str(vm.get("error_class") or "verify_error"),
                str(vm.get("error_message") or "cuda verify failed"),
                c_bytes,
            )
        c_bytes = int(vm.get("bytes_touched", c_bytes))
        ma = float(vm.get("max_abs_err") or 0.0)
        mr = float(vm.get("max_rel_err") or 0.0)
        mm = vm.get("signal_margin")
        max_a = max(max_a, ma) if math.isfinite(ma) else max_a
        max_r = max(max_r, mr) if math.isfinite(mr) else max_r
        if mm is not None:
            min_m = float(mm) if min_m is None else min(min_m, float(mm))
        if not vm.get("passed"):
            return (
                False,
                max_a,
                max_r,
                min_m,
                atol,
                rtol,
                str(vm.get("error_class") or "numerical_mismatch"),
                str(vm.get("error_message") or "cuda parity failed"),
                c_bytes,
            )
        if r_i == 0:
            first_paths = paths
    return True, max_a, max_r, min_m, atol, rtol, "", "ok", c_bytes


def _check_py_case(
    ref_fn: Callable[..., Any],
    case_doc: Mapping[str, Any],
    rep_records: Sequence[Mapping[str, Any]],
    res_out: Path,
    op_family: str,
    check_det: bool,
) -> tuple[bool, float, float, float | None, float, float, str, str, int]:
    cid = str(case_doc["case_id"])
    n_out = int(case_doc.get("num_outputs", 1))
    atol, rtol = get_tolerances(op_family, str(case_doc["dtype"]))
    in_specs = list(case_doc["input_specs"])
    kinds = list(case_doc["input_kinds"])
    out_dts = list(case_doc.get("output_dtypes") or [str(case_doc["dtype"])] * n_out)
    regime = str(case_doc.get("regime") or "standard")
    slot_u = case_doc.get("slot_upper")
    max_a = max_r = 0.0
    min_m: float | None = None
    first_raw = None
    c_bytes = 0
    ref_cache = {}
    for r_i, rec in enumerate(rep_records):
        paths = rec.get("paths") or []
        shapes = rec.get("shapes") or []
        r_seed = int(rec["seed"])
        if r_seed not in ref_cache:
            raw = ref_fn(
                *[
                    _generate_typed_tensor(
                        s,
                        _normalize_dtype_tag(d),
                        r_seed + i * 7919,
                        regime,
                        kinds[i] if i < len(kinds) else "float",
                        slot_u,
                    )[0]
                    for i, (s, d) in enumerate(in_specs)
                ]
            )
            ref_cache[r_seed] = [
                (_shape_of_nested(it), _flatten_nested(it))
                for it in (list(raw) if n_out > 1 else [raw])
            ]
        packed = ref_cache[r_seed]
        c_bytes = compute_bytes_touched(
            in_specs,
            [
                (s, out_dts[oi] if oi < len(out_dts) else str(case_doc["dtype"]))
                for oi, (s, _) in enumerate(packed)
            ],
        )
        if len(paths) != n_out or len(shapes) != n_out:
            return (
                False,
                max_a,
                max_r,
                min_m,
                atol,
                rtol,
                "output_count_mismatch",
                f"{cid}: expected {n_out}",
                c_bytes,
            )
        rep_bytes = []
        for oi in range(n_out):
            op = Path(str(paths[oi]))
            if not op.is_file() or op.is_symlink() or not op.resolve().is_relative_to(res_out):
                return (
                    False,
                    max_a,
                    max_r,
                    min_m,
                    atol,
                    rtol,
                    "invalid_output_path",
                    f"invalid path {cid}[{oi}]",
                    c_bytes,
                )
            rep_bytes.append(op.read_bytes())
            r_shp, r_flat = packed[oi]
            if tuple(int(d) for d in shapes[oi]) != r_shp:
                return (
                    False,
                    max_a,
                    max_r,
                    min_m,
                    atol,
                    rtol,
                    "shape_mismatch",
                    f"{cid}[{oi}]: expected {r_shp}, got {tuple(shapes[oi])}",
                    c_bytes,
                )
            odt = _normalize_dtype_tag(out_dts[oi] if oi < len(out_dts) else case_doc["dtype"])
            oat, ort = (0.0, 0.0) if odt in _INT_DTYPES else (atol, rtol)
            ok_c, ma, mr, mm, ec, em = compare_buffers_strict(
                r_flat,
                read_binary_f64(op),
                atol=oat,
                rtol=ort,
                require_signal_margin=regime not in {"all_zeros", "near_zero"}
                and odt not in _INT_DTYPES,
            )
            max_a = max(max_a, ma) if math.isfinite(ma) else max_a
            max_r = max(max_r, mr) if math.isfinite(mr) else max_r
            if mm is not None:
                min_m = mm if min_m is None else min(min_m, mm)
            if not ok_c:
                return False, max_a, max_r, min_m, atol, rtol, ec, f"{cid}[{oi}]: {em}", c_bytes
        if check_det:
            if r_i == 0:
                first_raw = rep_bytes
            elif rep_bytes != first_raw:
                return (
                    False,
                    max_a,
                    max_r,
                    min_m,
                    atol,
                    rtol,
                    "non_deterministic",
                    f"bitwise mismatch on {cid}",
                    c_bytes,
                )
    return True, max_a, max_r, min_m, atol, rtol, "", "ok", c_bytes


def _extract_cuda_events(
    meta: Sequence[Mapping[str, Any]], wall_key: str
) -> tuple[bool, str, list[float], list[float]]:
    meds = []
    tots = []
    for e in meta:
        em = e.get("event_median_us")
        et = e.get("event_total_us")
        tw = float(e[wall_key])
        if not (
            isinstance(em, (int, float))
            and isinstance(et, (int, float))
            and math.isfinite(float(em))
            and math.isfinite(float(et))
            and float(em) > 0
            and float(et) > 0
        ):
            return False, "missing_or_malformed_cuda_event_timing", [], []
        if tw < float(et) * 0.80:
            return False, "event_wall_clock_mismatch", [], []
        if float(et) >= 2000.0 and tw > float(et) * 4.0 + 150_000.0:
            return False, "event_wall_clock_upper_mismatch", [], []
        meds.append(float(em))
        tots.append(float(et))
    return True, "", meds, tots


def _measure_noop_calibration(
    cand_meta: Sequence[Mapping[str, Any]],
    cases: Sequence[Mapping[str, Any]],
    logs_dir: Path,
    iso: str,
    timeout_s: float,
    gpu_device: int | str | None,
    deadline: float,
) -> tuple[bool, dict[str, float]]:
    samples: dict[str, list[float]] = {}
    warm = next((c for c in cases if not c.get("timed")), None)
    with tempfile.TemporaryDirectory(prefix="actuator-kver-noop-") as ntmp:
        with _WorkerSession(
            job_payload={
                "backend": "python_array",
                "source": _TRUSTED_NOOP_KERNEL_SOURCE,
                "entrypoint": "run_kernel",
                "knobs": {},
                "cpu_limit_s": int(max(5, timeout_s)),
            },
            work_dir=Path(ntmp),
            log_dir=logs_dir,
            role="noop",
            isolation_mode=iso,
            timeout_s=timeout_s,
            gpu_device=gpu_device,
        ) as nw:
            ok_nr, nr = nw.wait_ready(deadline)
            if not ok_nr or not nr.get("compiled"):
                return False, {}
            if warm is not None:
                _run_batch_rpc(
                    nw,
                    "python_array",
                    warm,
                    seed=secrets.randbits(63),
                    n_reps=1,
                    timed=False,
                    k_cycles=1,
                    check_cycle=0,
                    deadline=deadline,
                    num_out_override=1,
                )
            warmed = set()
            for e in cand_meta:
                tc = e["case"]
                cid = str(e["case_id"])
                if cid not in warmed:
                    warmed.add(cid)
                    _run_batch_rpc(
                        nw,
                        "python_array",
                        tc,
                        seed=secrets.randbits(63),
                        n_reps=1,
                        timed=False,
                        k_cycles=1,
                        check_cycle=0,
                        deadline=deadline,
                        num_out_override=1,
                    )
                ok_nd, tu, _ = _run_batch_rpc(
                    nw,
                    "python_array",
                    tc,
                    seed=int(e["seed"]),
                    n_reps=int(e["n_reps"]),
                    timed=True,
                    k_cycles=1,
                    check_cycle=0,
                    deadline=deadline,
                    num_out_override=1,
                )
                if not ok_nd:
                    return False, {}
                samples.setdefault(cid, []).append(tu)
    return True, {k: sorted(v)[len(v) // 2] for k, v in samples.items()}


def _aggregate_timing(
    ctx: Mapping[str, Any],
    run_data: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    logs_dir: Path,
    cfg: Mapping[str, Any],
) -> TimingResult:
    backend = ctx["backend"]
    iso = ctx["isolation_mode"]
    timeout_s = ctx["timeout_s"]
    deadline = cfg["deadline"]
    cand_meta = run_data["cand_meta"]
    base_meta = run_data["base_meta"]
    b_us = cfg["baseline_us"]
    interleaved = run_data["interleaved"]
    total_reps = cfg["total_reps"]
    eff_bytes = cfg["eff_bytes"]
    roofline = cfg["roofline"]
    cand_s = []
    base_s = []
    c_tots = []
    b_tots = []
    cal_ok = True
    cal_reason = ""
    if backend == "cuda_torch":
        cal_ok, cal_reason, cand_s, c_tots = _extract_cuda_events(cand_meta, "t_cand_us")
        if cal_ok and b_us is None and base_meta:
            ok_b, _, bs, bt = _extract_cuda_events(base_meta, "t_base_us")
            if ok_b:
                base_s = bs
                b_tots = bt
    else:
        ok_n, n_med = _measure_noop_calibration(
            cand_meta, cases, logs_dir, iso, timeout_s, cfg["gpu_device"], deadline
        )
        if not ok_n:
            cal_ok = False
            cal_reason = "noop_calibration_failed"
        else:
            cand_s = [
                max(
                    1e-3,
                    (
                        (float(e["t_cand_us"]) - n_med[str(e["case_id"])])
                        if float(e["t_cand_us"]) > n_med[str(e["case_id"])]
                        else float(e["t_cand_us"])
                    )
                    / float(max(1, int(e["n_reps"]))),
                )
                for e in cand_meta
                if str(e["case_id"]) in n_med
            ]
            if b_us is None:
                base_s = [
                    max(
                        1e-3,
                        (
                            (float(be["t_base_us"]) - n_med[str(be["case_id"])])
                            if float(be["t_base_us"]) > n_med[str(be["case_id"])]
                            else float(be["t_base_us"])
                        )
                        / float(max(1, int(be["n_reps"]))),
                    )
                    for be in base_meta
                    if str(be["case_id"]) in n_med
                ]

    m_us = m_base = None
    if (
        b_us is None
        and interleaved
        and len(cand_s) == total_reps
        and len(base_s) == total_reps
        and cand_s
    ):
        paired = sorted(
            (
                (c, b, b / c)
                for c, b in zip(cand_s, base_s, strict=True)
                if math.isfinite(c) and math.isfinite(b) and c > 0 and b > 0
            ),
            key=lambda x: x[2],
        )
        if len(paired) == total_reps:
            m_us = paired[len(paired) // 2][0]
            m_base = paired[len(paired) // 2][1]
    else:
        if len(cand_s) == total_reps and cand_s:
            oc = sorted(cand_s)
            m_us = float(oc[1 if (backend == "cuda_torch" and len(oc) >= 4) else len(oc) // 2])
        m_base = (
            float(b_us)
            if b_us is not None
            else (
                float(
                    sorted(base_s)[
                        1 if (backend == "cuda_torch" and len(base_s) >= 4) else len(base_s) // 2
                    ]
                )
                if len(base_s) == total_reps and base_s
                else None
            )
        )

    valid = (
        cal_ok
        and m_us is not None
        and math.isfinite(m_us)
        and m_us > 0.0
        and len(cand_s) == total_reps
    )
    reason = "ok" if valid else (cal_reason or "missing_or_malformed_timing")
    if valid and backend == "cuda_torch":
        min_ct = min(c_tots) if c_tots else 0.0
        min_bt = min(b_tots) if b_tots else min_ct
        if (m_base is not None and m_base < 2.0 and min_bt < 200.0) or (
            m_us is not None and m_us < 2.0 and min_ct < 200.0
        ):
            valid = False
            reason = "sub_resolution"
    floor_check = None
    if valid and roofline is not None and m_us is not None:
        floor_check = check_physical_floor(
            measured_us=m_us,
            bytes_touched=eff_bytes,
            sustained_bw_bytes_per_s=roofline.sustained_bw_bytes_per_s,
            theoretical_bw_bytes_per_s=roofline.theoretical_bw_bytes_per_s,
        )
        if not floor_check.valid:
            valid = False
            reason = floor_check.reason
    sp = (
        round(float(m_base) / float(m_us), 4)
        if (valid and m_us and m_base and m_base > 0.0)
        else None
    )
    return TimingResult(
        valid,
        float(m_us) if valid and m_us else None,
        float(m_base) if m_base else None,
        sp,
        total_reps,
        interleaved,
        backend == "cuda_torch",
        True,
        floor_check,
        reason,
        "tier_0",
    )


def _grade_one_case(
    case_doc: Mapping[str, Any],
    child_outputs: Mapping[str, list[dict[str, Any]]],
    backend: str,
    trusted: _WorkerSession | None,
    ref_fn: Callable[..., Any] | None,
    res_out: Path,
    op_family: str,
    n_reps: int,
    check_det: bool,
    deadline: float,
) -> tuple[bool, float, float, float | None, float, float, str, str, int]:
    cid = str(case_doc["case_id"])
    reps, (atol, rtol) = child_outputs.get(cid), get_tolerances(op_family, str(case_doc["dtype"]))
    if not reps or len(reps) < int(case_doc.get("repeats", 1)) * (
        n_reps if case_doc.get("timed") else 1
    ):
        return (
            False,
            0.0,
            0.0,
            None,
            atol,
            rtol,
            "missing_output",
            f"missing output buffer(s) for {cid}",
            0,
        )
    if backend == "cuda_torch":
        assert trusted is not None
        return _check_cuda_case(trusted, case_doc, reps, res_out, op_family, check_det, deadline)
    assert ref_fn is not None
    return _check_py_case(ref_fn, case_doc, reps, res_out, op_family, check_det)


def _grade_all_stages(
    cases: Sequence[Mapping[str, Any]],
    skipped: Sequence[str],
    child_outputs: Mapping[str, list[dict[str, Any]]],
    backend: str,
    trusted: _WorkerSession | None,
    ref_fn: Callable[..., Any] | None,
    res_out: Path,
    op_family: str,
    n_reps: int,
    deadline: float,
) -> tuple[list[StageResult], bool, str, str]:
    results = []
    any_fail = False
    f_cls = ""
    f_msg = ""
    for sname in STAGE_NAMES:
        if sname in skipped:
            results.append(
                StageResult(
                    stage=sname, passed=False, skipped=True, message="skipped in quick mode"
                )
            )
            continue
        s_cases = [c for c in cases if c["stage"] == sname]
        ok_s = True
        ma = 0.0
        mr = 0.0
        mm = None
        at = 0.0
        rt = 0.0
        ec = ""
        em = "ok"
        for c in s_cases:
            ok_c, ca, cr, cm, cat, crt, cec, cem, _ = _grade_one_case(
                c,
                child_outputs,
                backend,
                trusted,
                ref_fn,
                res_out,
                op_family,
                n_reps,
                sname == "determinism",
                deadline,
            )
            at = max(at, cat)
            rt = max(rt, crt)
            ma = max(ma, ca)
            mr = max(mr, cr)
            if cm is not None:
                mm = cm if mm is None else min(mm, cm)
            if not ok_c:
                ok_s = False
                ec = cec
                em = cem
                break
        results.append(
            StageResult(
                sname,
                ok_s,
                False,
                len(s_cases),
                ma if ok_s else None,
                mr if ok_s else None,
                at,
                rt,
                mm,
                ec,
                em,
            )
        )
        if not ok_s:
            any_fail = True
            if not f_cls:
                f_cls = ec
                f_msg = em
    return results, any_fail, f_cls, f_msg


def verify_kernel_candidate(
    *,
    candidate_source: str,
    reference_fn: Callable[..., Any] | None = None,
    op_family: str,
    bytes_touched: int | None = None,
    roofline: RooflineMeasurement | None = None,
    knobs: Mapping[str, Any] | None = None,
    allowed_knobs: Mapping[str, KnobSpec] | None = None,
    entrypoint: str = "run_kernel",
    num_inputs: int = 1,
    case_specs: Sequence[Mapping[str, Any]] | None = None,
    skipped_stages_override: Sequence[str] | None = None,
    baseline_us: float | None = None,
    baseline_source: str | None = None,
    reference_source: str | None = None,
    quick: bool = False,
    isolation: str = "subprocess_local",
    backend: str = "python_array",
    timeout_s: float = 30.0,
    base_seed: int = 1337,
    timed_rounds: int | None = None,
    require_negative_control: bool = False,
    gpu_device: int | str | None = None,
) -> VerificationReceipt:
    """Run true process-separated, parent-graded verification for one untrusted kernel candidate."""
    norm_backend = str(backend or "python_array").strip().lower()
    if norm_backend not in {"python_array", "cuda_torch"}:
        raise ValueError(
            f"Unsupported backend {backend!r}; expected 'python_array' or 'cuda_torch'."
        )
    if norm_backend == "python_array" and reference_fn is None:
        raise ValueError("backend='python_array' requires a callable reference_fn.")
    iso = resolve_isolation_mode(isolation, backend=norm_backend)
    eff_t = max(float(timeout_s), 120.0) if norm_backend == "cuda_torch" else float(timeout_s)
    ctx = {
        "op_family": op_family,
        "cand_sha": hashlib.sha256(candidate_source.encode()).hexdigest(),
        "backend": norm_backend,
        "isolation_mode": iso,
        "device": "cpu",
        "neg_ok": False,
        "t0": time.perf_counter_ns(),
        "timeout_s": eff_t,
    }

    ok_k, k_errs = validate_knobs(knobs, allowed_knobs)
    if not ok_k:
        return _fail_receipt(ctx, "invalid_knobs", "; ".join(k_errs), known_knobs=False)
    ok_a, a_cls, a_msg = validate_kernel_source_ast(candidate_source)
    if not ok_a:
        return _fail_receipt(ctx, a_cls, a_msg)
    if require_negative_control:
        ctx["neg_ok"] = verify_negative_control(
            reference_fn=reference_fn,
            op_family=op_family,
            bytes_touched=bytes_touched,
            roofline=roofline,
            num_inputs=num_inputs,
            case_specs=case_specs,
            isolation=iso,
            backend=norm_backend,
            reference_source=reference_source or baseline_source,
            base_seed=base_seed,
            gpu_device=gpu_device,
        )
        if not ctx["neg_ok"]:
            raise CorrectnessGateError(
                "Negative-control witness unexpectedly passed the verification gate."
            )

    if case_specs is not None:
        cases = [dict(c) for c in case_specs]
        skipped = (
            list(skipped_stages_override)
            if skipped_stages_override is not None
            else [s for s in STAGE_NAMES if s not in {str(c.get("stage") or "") for c in cases}]
        )
    else:
        cases, skipped = _build_stage_cases(
            quick=quick,
            base_seed=base_seed,
            timed_rounds=int(timed_rounds or 5),
            num_inputs=num_inputs,
        )
    for c in cases:
        c["dtype"] = _normalize_dtype_tag(str(c.get("dtype") or "fp32"))
        c["input_specs"] = list(
            c.get("input_specs")
            or [
                ((int(c.get("size", 32)),), c["dtype"])
                for _ in range(int(c.get("num_inputs", num_inputs)))
            ]
        )
        c["input_kinds"] = list(c.get("input_kinds") or ["float"] * len(c["input_specs"]))

    deadline = time.monotonic() + eff_t
    n_reps = _GPU_TIMED_N_REPS if norm_backend == "cuda_torch" else _CPU_TIMED_N_REPS
    cfg = {
        "candidate_source": candidate_source,
        "baseline_source": baseline_source,
        "baseline_us": baseline_us,
        "entrypoint": entrypoint,
        "knobs": knobs or {},
        "gpu_device": gpu_device,
        "deadline": deadline,
        "n_reps": n_reps,
        "out_ext": ".pt" if norm_backend == "cuda_torch" else ".bin",
        "roofline": roofline,
    }

    with tempfile.TemporaryDirectory(prefix="actuator-kver-parent-") as ptmp:
        pdir = Path(ptmp)
        out_dir = pdir / "archived_outputs"
        logs_dir = pdir / "logs"
        cuda_dir = pdir / "trusted_cuda"
        out_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        fail_rec, rdata = _run_candidate_phase(ctx, cases, {"out": out_dir, "logs": logs_dir}, cfg)
        if fail_rec is not None:
            return fail_rec
        ctx["device"], replaced = rdata["device"], rdata["replaced"]

        trusted = None
        try:
            if norm_backend == "cuda_torch":
                cuda_dir.mkdir(parents=True, exist_ok=True)
                trusted = _WorkerSession(
                    job_payload={
                        "reference_source": reference_source or baseline_source or "",
                        "entrypoint": entrypoint,
                    },
                    work_dir=cuda_dir,
                    log_dir=logs_dir,
                    role="trusted_cuda",
                    isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
                    timeout_s=eff_t,
                    worker_module="actuator.kernels._cuda_ref_worker",
                    gpu_device=gpu_device,
                )
                ok_tr, tr = trusted.wait_ready(deadline)
                ctx["device"] = str(tr.get("device") or ctx["device"])
                if not ok_tr or not tr.get("ok"):
                    return _fail_receipt(
                        ctx,
                        str(tr.get("error_class") or "reference_error"),
                        str(tr.get("error_message") or trusted.stderr_text()),
                        compiled=True,
                        replaced=replaced,
                        stderr=trusted.stderr_text(),
                    )

            res_out = out_dir.resolve()
            stages, any_f, f_cls, f_msg = _grade_all_stages(
                cases,
                skipped,
                rdata["child_outputs"],
                norm_backend,
                trusted,
                reference_fn,
                res_out,
                op_family,
                n_reps,
                deadline,
            )
            if any_f:
                return _fail_receipt(
                    ctx,
                    f_cls or "correctness_failed",
                    f_msg,
                    compiled=True,
                    replaced=replaced,
                    stages=stages,
                    stderr=rdata["stderr"],
                )
            if skipped:
                return _fail_receipt(
                    ctx,
                    "incomplete_verification",
                    f"stages skipped: {', '.join(skipped)}",
                    status="INCOMPLETE",
                    compiled=True,
                    replaced=replaced,
                    stages=stages,
                    timing=TimingResult(
                        valid=False, reason="incomplete_verification_stages", worker_tier="tier_0"
                    ),
                    stderr=rdata["stderr"],
                )

            t_cases = [c for c in cases if c.get("timed")]
            if not t_cases:
                return _fail_receipt(
                    ctx,
                    "missing_timed_output",
                    "no timed cases scheduled",
                    compiled=True,
                    replaced=replaced,
                    stages=stages,
                )
            actual_b = None
            tot_r = 0
            for tc in t_cases:
                tot_r += int(tc.get("repeats", 1))
                ok_t, _, _, _, _, _, tec, tem, tb = _grade_one_case(
                    tc,
                    rdata["child_outputs"],
                    norm_backend,
                    trusted,
                    reference_fn,
                    res_out,
                    op_family,
                    n_reps,
                    False,
                    deadline,
                )
                if not ok_t:
                    return _fail_receipt(
                        ctx,
                        tec,
                        f"timed output parity failed: {tem}",
                        compiled=True,
                        replaced=replaced,
                        stages=stages,
                        timing=TimingResult(
                            valid=False,
                            timed_output_verified=False,
                            reason=f"timed_output_parity_failed:{tec}",
                            worker_tier="tier_0",
                        ),
                    )
                actual_b = tb if actual_b is None else actual_b

            eff_b = int(bytes_touched) if bytes_touched is not None else int(actual_b or 0)
            timing_res = _aggregate_timing(
                ctx, rdata, cases, logs_dir, {**cfg, "total_reps": tot_r, "eff_bytes": eff_b}
            )
            return VerificationReceipt(
                "PASS",
                True,
                True,
                iso,
                "tier_0",
                replaced,
                True,
                op_family,
                ctx["cand_sha"],
                norm_backend,
                ctx["device"],
                stages,
                ctx["neg_ok"],
                timing_res,
                "",
                "",
                {
                    "stderr": rdata["stderr"],
                    "parent_wall_us": round((time.perf_counter_ns() - ctx["t0"]) / 1000.0, 3),
                    "actual_timed_bytes_touched": eff_b,
                    "timing_clock": "cuda_event_with_parent_wall_crosscheck"
                    if norm_backend == "cuda_torch"
                    else "parent_process_separated",
                    "timing_method": "cuda_event_l2_flushed_wall_crosschecked"
                    if norm_backend == "cuda_torch"
                    else "trusted_noop_subtracted_zero_io",
                    "timed_n_reps": n_reps,
                    "gpu_k_cycles": int(rdata["cand_meta"][0].get("k_cycles", 1))
                    if norm_backend == "cuda_torch" and rdata["cand_meta"]
                    else 1,
                    "all_repeats_graded": True,
                    "fresh_independent_inputs_per_rep": True,
                    "fresh_inputs_per_cycle": all(
                        bool(m.get("fresh_inputs_per_cycle")) for m in rdata["cand_meta"]
                    )
                    if norm_backend == "cuda_torch" and rdata["cand_meta"]
                    else True,
                    "baseline_kernel_sha256": hashlib.sha256(
                        (baseline_source or reference_source or "").encode()
                    ).hexdigest()
                    if (baseline_source or reference_source)
                    else None,
                    "seed_source": "secrets_randbits_63_post_load",
                },
            )
        finally:
            if trusted is not None:
                trusted.close()


def verify_negative_control(
    *,
    reference_fn: Callable[..., Any] | None = None,
    op_family: str,
    bytes_touched: int | None = None,
    roofline: RooflineMeasurement | None = None,
    num_inputs: int = 1,
    case_specs: Sequence[Mapping[str, Any]] | None = None,
    isolation: str = "subprocess_local",
    backend: str = "python_array",
    reference_source: str | None = None,
    base_seed: int = 1337,
    gpu_device: int | str | None = None,
) -> bool:
    """Assert that deliberately broken (corrupt + NaN) kernels FAIL the verifier gate."""
    corrupt = textwrap.dedent(
        """\
        REPLACED_COUNT = 1
        def _fill(o, v):
            if hasattr(o, "numel"): return (o.float() * 0.0) + v
            return [_fill(i, v) for i in o] if isinstance(o, (list, tuple)) else v
        def run_kernel(*inputs, **kwargs): return _fill(inputs[0], 12345.6789)
        """
    )
    nan_w = textwrap.dedent(
        """\
        import math
        REPLACED_COUNT = 1
        def _nan(o):
            if hasattr(o, "numel"): return o.float() * float("nan")
            return [_nan(i) for i in o] if isinstance(o, (list, tuple)) else math.nan
        def run_kernel(*inputs, **kwargs): return _nan(inputs[0])
        """
    )
    kw = dict(
        reference_fn=reference_fn,
        op_family=op_family,
        bytes_touched=bytes_touched,
        roofline=roofline,
        num_inputs=num_inputs,
        case_specs=case_specs,
        quick=False,
        isolation=isolation,
        backend=backend,
        reference_source=reference_source,
        base_seed=base_seed,
        timed_rounds=1,
        require_negative_control=False,
        gpu_device=gpu_device,
    )
    r1 = verify_kernel_candidate(candidate_source=corrupt, **kw)
    r2 = verify_kernel_candidate(candidate_source=nan_w, **kw)
    return (not r1.correct and r1.status == "FAIL") and (not r2.correct and r2.status == "FAIL")
