"""Custom GPU kernel profiling, anti-cheat verification, synthesis, and serving-kit export.

Pure stdlib at import time: importing ``actuator.kernels`` never imports ``torch``
or ``triton``. GPU measurement and CUDA worker execution import PyTorch lazily
only inside runtime evaluation methods or isolated child workers.
"""

from __future__ import annotations

from typing import Any

from actuator.kernels.cli import (
    COMMAND as KERNEL_OPT_COMMAND,
    HELP as KERNEL_OPT_HELP,
    add_kernel_opt_subparser,
    run_kernel_opt_cli,
)
from actuator.kernels.profiler import (
    AMDAHL_HIGH_PCT,
    AMDAHL_MEDIUM_PCT,
    KernelHotspot,
    ProfileReport,
    TrafficShapeDistribution,
    aggregate_profile_events,
    amdahl_upper_bound,
    capture_proxy_traffic_shapes,
    classify_amdahl_tier,
    infer_op_family,
    profile_callable,
)
from actuator.kernels.proposer import (
    DEFAULT_KNOB_SPECS,
    AutotuneCacheKey,
    AutotuneResult,
    BoardEntry,
    DeterministicKnobAutotuner,
    EmmyCompileResult,
    EmmyPtxHook,
    ForkAndFlushProposer,
    ForgeTrajectoryRecord,
    RunLocalBoard,
    SynthesisReport,
    merkle_ast_hash,
)
from actuator.kernels.roofline import (
    DTYPE_ITEMSIZE_BYTES,
    GpuClockSnapshot,
    PhysicalFloorCheck,
    RooflineMeasurement,
    build_synthetic_roofline,
    check_physical_floor,
    compute_bytes_touched,
    compute_min_possible_us,
    measure_hbm_roofline,
    query_nvidia_smi_clocks,
    tensor_nbytes,
)
from actuator.kernels.serving_kit import (
    OPTIMIZATION_CLASS_BOUNDED_LOSS,
    OPTIMIZATION_CLASS_PARITY_PRESERVING,
    PARITY_MODE_TOKEN_IDENTICAL,
    PARITY_MODE_WITHIN_DTYPE_TOL,
    ParityDeclaration,
    PreflightResult,
    ServingModeSpec,
    build_serving_kit,
    normalize_vllm_dtype,
    preflight_serving_mode,
    verify_serving_kit,
)
from actuator.kernels.verifier import (
    ADVERSARIAL_CASES,
    DTYPE_TOLERANCES,
    EDGE_PRIME_SHAPES,
    ISOLATION_DOCKER_GPU,
    ISOLATION_SUBPROCESS_LOCAL,
    STAGE_NAMES,
    CorrectnessGateError,
    KnobSpec,
    StageResult,
    TimingResult,
    VerificationReceipt,
    build_docker_run_cmd,
    cast_nested_to_dtype,
    cast_value_to_dtype,
    compare_buffers_strict,
    generate_deterministic_input,
    resolve_isolation_mode,
    validate_kernel_source_ast,
    validate_knobs,
    verify_kernel_candidate,
    verify_negative_control,
)

__all__ = [
    "ADVERSARIAL_CASES",
    "AMDAHL_HIGH_PCT",
    "AMDAHL_MEDIUM_PCT",
    "DEFAULT_KNOB_SPECS",
    "DTYPE_ITEMSIZE_BYTES",
    "DTYPE_TOLERANCES",
    "EDGE_PRIME_SHAPES",
    "ISOLATION_DOCKER_GPU",
    "ISOLATION_SUBPROCESS_LOCAL",
    "KERNEL_OPT_COMMAND",
    "KERNEL_OPT_HELP",
    "OPTIMIZATION_CLASS_BOUNDED_LOSS",
    "OPTIMIZATION_CLASS_PARITY_PRESERVING",
    "PARITY_MODE_TOKEN_IDENTICAL",
    "PARITY_MODE_WITHIN_DTYPE_TOL",
    "STAGE_NAMES",
    "AutotuneCacheKey",
    "AutotuneResult",
    "BoardEntry",
    "CorrectnessGateError",
    "DeterministicKnobAutotuner",
    "EmmyCompileResult",
    "EmmyPtxHook",
    "ForkAndFlushProposer",
    "ForgeTrajectoryRecord",
    "GpuClockSnapshot",
    "KernelHotspot",
    "KnobSpec",
    "ParityDeclaration",
    "PhysicalFloorCheck",
    "PreflightResult",
    "ProfileReport",
    "RooflineMeasurement",
    "RunLocalBoard",
    "ServingModeSpec",
    "StageResult",
    "SynthesisReport",
    "TimingResult",
    "TrafficShapeDistribution",
    "VerificationReceipt",
    "add_kernel_opt_subparser",
    "aggregate_profile_events",
    "amdahl_upper_bound",
    "build_docker_run_cmd",
    "build_serving_kit",
    "build_synthetic_roofline",
    "capture_proxy_traffic_shapes",
    "cast_nested_to_dtype",
    "cast_value_to_dtype",
    "check_physical_floor",
    "classify_amdahl_tier",
    "compare_buffers_strict",
    "compute_bytes_touched",
    "compute_min_possible_us",
    "generate_deterministic_input",
    "infer_op_family",
    "measure_hbm_roofline",
    "measure_metal_roofline",
    "merkle_ast_hash",
    "normalize_vllm_dtype",
    "preflight_serving_mode",
    "profile_callable",
    "query_nvidia_smi_clocks",
    "resolve_isolation_mode",
    "run_kernel_opt_cli",
    "tensor_nbytes",
    "validate_kernel_source_ast",
    "validate_knobs",
    "verify_kernel_candidate",
    "verify_mlx_kernel",
    "verify_negative_control",
    "verify_serving_kit",
]


def __getattr__(name: str) -> Any:
    """Lazily expose MLX/Metal kernel verification and roofline helpers without top-level mlx import."""
    if name in ("verify_mlx_kernel", "measure_metal_roofline"):
        from actuator.kernels import mlx_backend

        return getattr(mlx_backend, name)
    raise AttributeError(f"module 'actuator.kernels' has no attribute {name!r}")
