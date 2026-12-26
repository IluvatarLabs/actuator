"""Apple Silicon MLX/Metal side of the kernel verifier: its availability check and catalog
verification."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.kernels._worker import validate_kernel_source_ast
from actuator.kernels.roofline import RooflineMeasurement, measure_roofline
from actuator.kernels.verifier import BACKENDS, VerificationReceipt, reference_source, verify_task


def _require_mlx_metal() -> Any:
    try:
        import mlx.core as mx
    except ImportError as exc:
        raise ActuatorRefusal(
            f"MLX/Metal backend requires `mlx` on Apple Silicon ({type(exc).__name__}: {exc}).",
            code="mlx_unavailable",
            facts={"backend": "mlx_metal", "reason": "mlx_not_installed"},
            remedies=({"command": 'pip install "actuator-train[mlx]"'},),
        ) from exc
    if not mx.metal.is_available():
        raise ActuatorRefusal(
            "MLX/Metal backend requires an active Apple Silicon Metal GPU; refusing CPU fallback.",
            code="mlx_unavailable",
            facts={"backend": "mlx_metal", "reason": "metal_gpu_unavailable"},
        )
    return mx


@functools.cache
def default_metal_roofline() -> RooflineMeasurement:
    return measure_roofline("mlx_metal", quick=True)


def validate_mlx_kernel_source_ast(source: str) -> tuple[bool, str, str]:
    return validate_kernel_source_ast(source, "mlx_metal")


def reference_mlx_source(op_family: str) -> str:
    return reference_source(op_family, "mlx_metal")


def verify_mlx_kernel(
    op_family: str,
    candidate_source: str,
    *,
    shape_index: int = 0,
    timed_rounds: int = 3,
    n_timed_reps: int = 6,
    min_bracket_us: float = 2000.0,
    use_catalog_timed_shapes: bool = True,
    require_negative_control: bool = True,
    **options: Any,
) -> VerificationReceipt:
    """Verify and benchmark a candidate MLX/Metal kernel for one catalog task in isolated workers.

    Options: ``knobs``, ``allowed_knobs``, ``roofline``, ``quick``, ``entrypoint``,
    ``baseline_source``, ``baseline_us``, and ``timeout_s``.
    """
    from actuator.probes.envs.kernel_bench import build_kernel_bench_catalog

    catalog = build_kernel_bench_catalog([op_family])
    if not 0 <= shape_index < len(catalog):
        raise ValueError(f"shape_index must be in [0, {len(catalog) - 1}], got {shape_index}")
    _require_mlx_metal()
    tuned = replace(
        BACKENDS["mlx_metal"],
        n_reps=max(2, int(n_timed_reps)),
        target_bracket_us=max(float(min_bracket_us) * 2.5, 3500.0),
    )
    return verify_task(
        catalog[shape_index],
        candidate_source,
        backend=tuned,
        timed_rounds=timed_rounds,
        timed_shapes=None if use_catalog_timed_shapes else "small",
        require_negative_control=require_negative_control,
        **options,
    )
