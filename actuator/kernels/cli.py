"""CLI surface for ``actuator kernel-opt`` (``profile | bench | optimize | export-kit``).

Exposes :func:`add_kernel_opt_subparser` and :func:`run_kernel_opt_cli` (alongside
``COMMAND``, ``HELP``, ``add_arguments``, and ``run``) so ``actuator/cli/_main.py``
wires ``actuator kernel-opt`` in three lines with zero top-level ``torch`` imports.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.kernels.profiler import aggregate_profile_events, capture_proxy_traffic_shapes
from actuator.kernels.proposer import (
    DEFAULT_KNOB_SPECS,
    AutotuneCacheKey,
    DeterministicKnobAutotuner,
    EmmyPtxHook,
    ForkAndFlushProposer,
)
from actuator.kernels.roofline import (
    build_synthetic_roofline,
    measure_hbm_roofline,
    query_nvidia_smi_clocks,
)
from actuator.kernels.serving_kit import (
    OPTIMIZATION_CLASS_PARITY_PRESERVING,
    ParityDeclaration,
    preflight_serving_mode,
    verify_serving_kit,
)
from actuator.kernels.verifier import (
    verify_kernel_candidate,
    verify_negative_control,
)

__all__ = [
    "COMMAND",
    "HELP",
    "add_arguments",
    "add_kernel_opt_subparser",
    "resolve_kernel_backend",
    "run",
    "run_kernel_opt_cli",
]

COMMAND = "kernel-opt"
HELP = "profile hotspots, run env:kernel-bench, optimize GPU kernels, and export verified serving-kits"


def resolve_kernel_backend(requested: str) -> str:
    """Resolve kernel-opt backend (``auto`` -> ``cuda_torch`` -> ``mlx_metal`` -> ``python_array``; opt-in ``cpu_c11``).

    Zero top-level ``torch`` or ``mlx`` imports: inspects hardware via
    :func:`actuator.recipes.hardware.detect` and package availability via
    ``importlib.util.find_spec``.
    """
    norm = str(requested or "auto").strip().lower()
    if norm in ("cuda_torch", "mlx_metal", "python_array", "cpu_c11"):
        return norm
    if norm == "auto":
        import importlib.util

        from actuator.recipes.hardware import detect as _detect_hw

        hw_kind = _detect_hw().kind
        if hw_kind == "cuda" and importlib.util.find_spec("torch") is not None:
            return "cuda_torch"
        if hw_kind == "mps" and importlib.util.find_spec("mlx") is not None:
            return "mlx_metal"
        return "python_array"
    raise ActuatorRefusal(
        f"Unsupported kernel_opt backend {requested!r}; expected 'auto', 'cuda_torch', 'mlx_metal', 'python_array', or 'cpu_c11'.",
        code="invalid_kernel_opt_backend",
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach ``profile``, ``bench``, ``optimize``, and ``export-kit`` subcommands."""
    sub = parser.add_subparsers(dest="kernel_opt_action", metavar="ACTION")

    # 1. profile
    p_prof = sub.add_parser(
        "profile",
        help="profile model hotspots with Amdahl priority tiers or ingest proxy capture shapes",
    )
    p_prof.add_argument("--model", default="", help="Model ID or checkpoint path")
    p_prof.add_argument(
        "--proxy-log",
        default=None,
        metavar="FILE",
        help="Path to actuator/proxy SQLite (.db/.sqlite) or JSONL log for traffic shapes",
    )
    p_prof.add_argument(
        "--events-json",
        default=None,
        metavar="FILE",
        help="JSON file of recorded profiler events to aggregate offline",
    )
    p_prof.add_argument("--hidden-size", type=int, default=4096, help="Model hidden size")
    p_prof.add_argument("--num-heads", type=int, default=32, help="Attention head count")
    p_prof.add_argument("--head-dim", type=int, default=128, help="Per-head dimension")
    p_prof.add_argument("--roofline", action="store_true", help="Include live GPU HBM roofline probe")
    p_prof.add_argument("--device", type=int, default=0, help="CUDA device index")
    p_prof.add_argument("--out", default=None, metavar="FILE", help="Optional JSON output file")

    # 2. bench
    p_bench = sub.add_parser(
        "bench",
        help="inspect or evaluate the 15-family env:kernel-bench suite (60 tasks)",
    )
    p_bench.add_argument(
        "--families",
        default=None,
        help="Comma-separated subset of op families (default: all 15 families)",
    )
    p_bench.add_argument(
        "--list",
        dest="list_tasks",
        action="store_true",
        help="List all benchmark tasks and bytes-touched floors without running candidates",
    )
    p_bench.add_argument(
        "--candidates-dir",
        default=None,
        metavar="DIR",
        help="Optional directory of <task_id>.py or <op_family>.py candidate kernels to verify",
    )
    p_bench.add_argument(
        "--isolation",
        default="subprocess_local",
        choices=("auto", "docker_gpu", "docker_cpu", "subprocess_local"),
        help="Worker isolation mode (default: subprocess_local; untrusted cpu_c11 requires docker_cpu)",
    )
    p_bench.add_argument(
        "--backend",
        default="python_array",
        choices=("auto", "python_array", "cuda_torch", "mlx_metal", "cpu_c11"),
        help="Execution backend for candidate worker (default: python_array)",
    )
    p_bench.add_argument(
        "--tokenizer",
        default=None,
        metavar="PATH",
        help="Tokenizer path or model directory (for --backend cpu_c11)",
    )
    p_bench.add_argument(
        "--docker-image",
        default="actuator-cpu-c11:latest",
        help="Docker image for --isolation docker_cpu (default: actuator-cpu-c11:latest)",
    )
    p_bench.add_argument("--quick", action="store_true", help="Run smoke only (emits INCOMPLETE, never PASS)")
    p_bench.add_argument("--out", default=None, metavar="FILE", help="Optional JSON output file")

    # 3. optimize
    p_opt = sub.add_parser(
        "optimize",
        help="run deterministic knob autotune + Fork-and-Flush verification and stream Forge trajectories",
    )
    p_opt.add_argument("--op-family", required=True, help="Target op family (e.g. rmsnorm, gemm, softmax, tokenizer_encode)")
    p_opt.add_argument("--candidate", required=True, metavar="FILE", help="Candidate Python/Triton or C11 kernel file")
    p_opt.add_argument("--model-sha", default="default", help="Model digest for deterministic autotune cache key")
    p_opt.add_argument("--gpu-arch", default="sm_90", help="GPU architecture tag for cache key")
    p_opt.add_argument("--driver-ver", default="unknown", help="NVIDIA driver version for cache key")
    p_opt.add_argument("--out", required=True, metavar="DIR", help="Output run directory for board and trajectories")
    p_opt.add_argument("--max-seconds", type=float, default=60.0, help="Autotuner wall-clock budget in seconds")
    p_opt.add_argument(
        "--isolation",
        default="subprocess_local",
        choices=("auto", "docker_gpu", "docker_cpu", "subprocess_local"),
    )
    p_opt.add_argument(
        "--backend",
        default="python_array",
        choices=("auto", "python_array", "cuda_torch", "mlx_metal", "cpu_c11"),
    )
    p_opt.add_argument(
        "--tokenizer",
        default=None,
        metavar="PATH",
        help="Tokenizer path or model directory (required for --backend cpu_c11)",
    )
    p_opt.add_argument(
        "--docker-image",
        default="actuator-cpu-c11:latest",
        help="Docker image for --isolation docker_cpu (default: actuator-cpu-c11:latest)",
    )
    p_opt.add_argument("--negative-control", action="store_true", help="Run broken negative-control witness first")
    p_opt.add_argument(
        "--roofline",
        action="store_true",
        help="Include live GPU HBM roofline probe telemetry when running on CUDA",
    )
    p_opt.add_argument(
        "--parity-receipt",
        default=None,
        metavar="FILE",
        help="Optional measured model-level parity JSON receipt (if omitted, parity is recorded honestly as unverified)",
    )

    # 4. export-kit
    p_kit = sub.add_parser(
        "export-kit",
        help="build, SHA-256 verify, or dry-run preflight a GPU kernel serving-kit",
    )
    p_kit.add_argument("source", help="Kernel-opt run directory or existing serving-kit directory")
    p_kit.add_argument("--out", default=None, metavar="DIR", help="Destination directory for serving-kit/")
    p_kit.add_argument("--dry-run", action="store_true", help="Run preflight validation without exporting")
    p_kit.add_argument("--mode", default=None, help="Serving mode name for --dry-run preflight")
    p_kit.add_argument(
        "--extra-flag",
        action="append",
        default=[],
        help="Extra serving flag to validate during --dry-run (refused if unmeasured)",
    )
    p_kit.add_argument("--gpu-arch", default=None, help="Optional target GPU architecture check for preflight")
    p_kit.add_argument(
        "--parity-receipt",
        default=None,
        metavar="FILE",
        help="Optional measured model-level parity JSON receipt to attach when exporting",
    )


def add_kernel_opt_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Register ``actuator kernel-opt`` on a parent argparse subparsers object."""
    parser = subparsers.add_parser(COMMAND, help=HELP)
    add_arguments(parser)
    parser.set_defaults(_handler=run_kernel_opt_cli)
    return parser


def _emit_json(payload: dict[str, Any], out_path: str | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if out_path:
        dest = Path(out_path).expanduser()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
    print(text, end="")


def _infer_autotune_search_space(candidate_source: str) -> dict[str, list[int]]:
    """Inspect candidate ``run_kernel`` signature via AST (never executing it) to choose a valid knob grid."""
    default_grid = {"BLOCK_M": [32, 64], "num_warps": [2, 4]}
    try:
        tree = ast.parse(candidate_source)
    except SyntaxError:
        return {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run_kernel":
            if node.args.kwarg is not None:
                return default_grid
            accepted = {arg.arg for arg in (*node.args.args, *node.args.kwonlyargs)}
            grid: dict[str, list[int]] = {}
            for knob_name, spec in DEFAULT_KNOB_SPECS.items():
                if knob_name in accepted and spec.allowed_values:
                    grid[knob_name] = [int(v) for v in spec.allowed_values[:2]]
            return grid
    return {}


def _load_and_validate_parity_receipt(path_str: str) -> dict[str, Any]:
    p_path = Path(path_str).expanduser()
    if not p_path.is_file():
        raise ActuatorRefusal(f"Parity receipt file not found: {p_path}")
    try:
        raw = json.loads(p_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ActuatorRefusal(f"Could not parse parity receipt {p_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ActuatorRefusal(f"Parity receipt {p_path} must contain a JSON object.")
    decl = ParityDeclaration(
        mode=str(raw.get("mode") or ""),
        num_prompts=int(raw.get("num_prompts") or 0),
        matched_prompts=int(raw.get("matched_prompts") or 0),
        atol=raw.get("atol"),
        rtol=raw.get("rtol"),
        top1_agreement=raw.get("top1_agreement"),
        dtype=str(raw.get("dtype") or "bf16"),
    )
    errs = decl.validate()
    if errs:
        raise ActuatorRefusal(f"Invalid parity receipt {p_path}: {'; '.join(errs)}")
    return decl.as_dict()


def _cmd_profile(args: argparse.Namespace) -> int:
    traffic = None
    if args.proxy_log:
        try:
            traffic = capture_proxy_traffic_shapes(
                args.proxy_log,
                hidden_size=int(args.hidden_size),
                num_heads=int(args.num_heads),
                head_dim=int(args.head_dim),
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise ActuatorRefusal(f"Could not read proxy capture log {args.proxy_log}: {exc}") from exc

    events: list[dict[str, Any]] = []
    if args.events_json:
        ev_path = Path(args.events_json).expanduser()
        if not ev_path.is_file():
            raise ActuatorRefusal(f"Profiler events file not found: {ev_path}")
        loaded = json.loads(ev_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            events = [e for e in loaded if isinstance(e, dict)]

    report = aggregate_profile_events(events, model_id=str(args.model or ""), traffic_shapes=traffic)
    payload: dict[str, Any] = report.as_dict()
    if args.roofline:
        try:
            payload["roofline"] = measure_hbm_roofline(device_index=int(args.device)).as_dict()
        except Exception as exc:
            clocks = query_nvidia_smi_clocks(device_index=int(args.device))
            payload["roofline"] = {
                "available": False,
                "error": str(exc),
                "clock_snapshot": clocks.as_dict(),
            }

    if not report.hotspots:
        payload["ok"] = False
        payload["error"] = "no_hotspots_measured"
        _emit_json(payload, args.out)
        print(
            "Error: kernel-opt profile measured 0 hotspots. Supply --events-json with recorded "
            "profiler events or run a live GPU profile on a CUDA host.",
            file=sys.stderr,
        )
        return 2

    payload["ok"] = True
    _emit_json(payload, args.out)
    return 0


def _validate_backend_isolation(resolved_backend: str, isolation: str) -> None:
    """Reject incompatible (backend, isolation) pairs loudly BEFORE dispatch."""
    norm_iso = str(isolation or "auto").strip().lower()
    if norm_iso == "docker_cpu" and resolved_backend != "cpu_c11":
        raise ActuatorRefusal(
            f"`--isolation docker_cpu` is only supported with `--backend cpu_c11` "
            f"(got `--backend {resolved_backend}`).",
            code="incompatible",
            facts={"backend": resolved_backend, "isolation": norm_iso},
        )
    if norm_iso in ("docker_gpu", "docker") and resolved_backend == "cpu_c11":
        raise ActuatorRefusal(
            "`--isolation docker_gpu` is incompatible with `--backend cpu_c11`; "
            "use `--isolation docker_cpu`.",
            code="incompatible",
            facts={"backend": resolved_backend, "isolation": norm_iso},
        )


def _cmd_bench(args: argparse.Namespace) -> int:
    resolved_backend = resolve_kernel_backend(getattr(args, "backend", "python_array"))
    _validate_backend_isolation(resolved_backend, getattr(args, "isolation", "subprocess_local"))
    families = (
        [f.strip() for f in args.families.split(",") if f.strip()]
        if args.families
        else None
    )
    if resolved_backend == "cpu_c11":
        from actuator.probes.envs.tokenizer_bench import TokenizerBenchEnvironment

        try:
            tok_env = TokenizerBenchEnvironment(
                families=families,
                tokenizer_or_path=getattr(args, "tokenizer", None),
                isolation=args.isolation,
                docker_image=str(getattr(args, "docker_image", "actuator-cpu-c11:latest")),
            )
        except ValueError as exc:
            raise ActuatorRefusal(str(exc)) from exc

        if args.list_tasks or not args.candidates_dir:
            payload = {
                "environment": f"env:{tok_env.name}",
                "backend": resolved_backend,
                "num_families": len({s.op_family for s in tok_env.catalog}),
                "num_tasks": len(tok_env.catalog),
                "tasks": [s.as_dict() for s in tok_env.catalog],
            }
            _emit_json(payload, args.out)
            return 0

        cand_dir = Path(args.candidates_dir).expanduser()
        if not cand_dir.is_dir():
            raise ActuatorRefusal(f"Candidates directory does not exist: {cand_dir}")

        grades = []
        for task in tok_env.tasks():
            spec_id = task.task_id
            fam = str(task.metadata.get("op_family") or "")
            cand_file = cand_dir / f"{spec_id}.c"
            if not cand_file.is_file():
                cand_file = cand_dir / f"{fam}.c"
            if not cand_file.is_file():
                continue
            src = cand_file.read_text(encoding="utf-8")
            grades.append(
                tok_env.grade(
                    f"```c\n{src}\n```",
                    task,
                    quick=bool(args.quick),
                )
            )
        summary = tok_env.summarize_results(grades)
        summary["backend"] = resolved_backend
        summary["grades"] = [g.as_dict() for g in grades]
        _emit_json(summary, args.out)
        return 0

    from actuator.probes.envs.kernel_bench import KernelBenchEnvironment

    try:
        env = KernelBenchEnvironment(
            families=families,
            isolation=args.isolation,
            backend=resolved_backend,
        )
    except ValueError as exc:
        raise ActuatorRefusal(str(exc)) from exc

    if args.list_tasks or not args.candidates_dir:
        payload = {
            "environment": f"env:{env.name}",
            "backend": resolved_backend,
            "num_families": len({s.op_family for s in env.catalog}),
            "num_tasks": len(env.catalog),
            "tasks": [s.as_dict() for s in env.catalog],
        }
        _emit_json(payload, args.out)
        return 0

    cand_dir = Path(args.candidates_dir).expanduser()
    if not cand_dir.is_dir():
        raise ActuatorRefusal(f"Candidates directory does not exist: {cand_dir}")

    evaluator = None
    if resolved_backend == "mlx_metal":
        from actuator.kernels.mlx_backend import verify_mlx_kernel

        family_shape_index: dict[str, int] = {}
        fam_counts: dict[str, int] = {}
        for spec_item in env.catalog:
            idx = fam_counts.get(spec_item.op_family, 0)
            family_shape_index[spec_item.task_id] = idx
            fam_counts[spec_item.op_family] = idx + 1

        def _mlx_evaluator(src: str, task_spec: Any) -> Any:
            return verify_mlx_kernel(
                task_spec.op_family,
                src,
                shape_index=family_shape_index.get(task_spec.task_id, 0),
                quick=bool(args.quick),
            )

        evaluator = _mlx_evaluator

    grades = []
    for task in env.tasks():
        spec_id = task.task_id
        fam = str(task.metadata.get("op_family") or "")
        cand_file = cand_dir / f"{spec_id}.py"
        if not cand_file.is_file():
            cand_file = cand_dir / f"{fam}.py"
        if not cand_file.is_file():
            continue
        src = cand_file.read_text(encoding="utf-8")
        grades.append(
            env.grade(
                f"```python\n{src}\n```",
                task,
                evaluator=evaluator,
                quick=bool(args.quick),
            )
        )

    summary = env.summarize_results(grades)
    summary["backend"] = resolved_backend
    summary["grades"] = [g.as_dict() for g in grades]
    _emit_json(summary, args.out)
    return 0


def _cmd_optimize_cpu_c11(args: argparse.Namespace) -> int:
    from actuator.kernels.cpu_c11 import (
        FIRST_PARTY_ATOK_REFERENCE_PATH,
        first_party_atok_reference_sha256,
        verify_cpu_c11_candidate,
        verify_cpu_c11_negative_controls,
        verify_first_party_atok_reference,
    )

    tok_target = getattr(args, "tokenizer", None)
    if not tok_target:
        raise ActuatorRefusal(
            "`actuator kernel-opt optimize --backend cpu_c11` requires `--tokenizer PATH`.",
            code="setting_unknown",
        )

    raw_cand = str(args.candidate or "").strip()
    if raw_cand in ("builtin", "first_party", "atok_reference"):
        cand_path = FIRST_PARTY_ATOK_REFERENCE_PATH
        candidate_source = cand_path.read_text(encoding="utf-8")
        is_first_party = True
    else:
        cand_path = Path(raw_cand).expanduser()
        if not cand_path.is_file():
            raise ActuatorRefusal(f"Candidate C11 file does not exist: {cand_path}")
        candidate_source = cand_path.read_text(encoding="utf-8")
        import hashlib

        is_first_party = (
            hashlib.sha256(candidate_source.encode("utf-8")).hexdigest()
            == first_party_atok_reference_sha256()
        )

    if args.negative_control:
        neg_report = verify_cpu_c11_negative_controls(tok_target)
        if not neg_report["all_passed"]:
            raise ActuatorRefusal("cpu_c11 negative-control suite failed to reject a broken/unsafe witness.")

    run_dir = Path(args.out).expanduser()
    run_dir.mkdir(parents=True, exist_ok=True)

    if is_first_party and args.isolation != "docker_cpu":
        receipt = verify_first_party_atok_reference(
            tokenizer_or_path=tok_target,
            source_path=cand_path,
            op_family=str(args.op_family),
        )
    else:
        receipt = verify_cpu_c11_candidate(
            candidate_source=candidate_source,
            tokenizer_or_path=tok_target,
            op_family=str(args.op_family),
            isolation=str(args.isolation),
            docker_image=str(getattr(args, "docker_image", "actuator-cpu-c11:latest")),
        )

    # Archive untrusted C strictly as a plain-text report artifact (never exported to host serving-kit).
    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{args.op_family}_candidate.c.txt").write_text(candidate_source, encoding="utf-8")

    result_doc: dict[str, Any] = {
        "model_id": str(args.model_sha),
        "backend": "cpu_c11",
        "op_family": str(args.op_family),
        "isolation": receipt.isolation_mode,
        "first_party_reference": is_first_party,
        "verification_receipts": [receipt.as_dict()],
    }
    (run_dir / "kernel_opt_result.json").write_text(
        json.dumps(result_doc, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _emit_json(result_doc, None)
    return 0 if (receipt.correct and receipt.status == "PASS") else 2


def _cmd_optimize(args: argparse.Namespace) -> int:
    resolved_backend = resolve_kernel_backend(getattr(args, "backend", "python_array"))
    _validate_backend_isolation(resolved_backend, getattr(args, "isolation", "subprocess_local"))
    if resolved_backend == "cpu_c11":
        return _cmd_optimize_cpu_c11(args)

    from actuator.probes.envs.kernel_bench import (
        build_family_case_specs,
        build_kernel_bench_catalog,
        reference_python_op,
        reference_python_source,
        reference_torch_source,
    )
    raw_cand = str(args.candidate or "").strip()
    if raw_cand == "builtin" or raw_cand.startswith("builtin:"):
        builtin_fam = raw_cand.split(":", 1)[1].strip() if ":" in raw_cand else ""
        if not builtin_fam or builtin_fam == "auto":
            builtin_fam = str(args.op_family)
        try:
            if resolved_backend == "cuda_torch":
                candidate_source = reference_torch_source(builtin_fam)
            elif resolved_backend == "mlx_metal":
                from actuator.kernels.mlx_backend import reference_mlx_source

                candidate_source = reference_mlx_source(builtin_fam)
            else:
                candidate_source = reference_python_source(builtin_fam)
        except ValueError as exc:
            raise ActuatorRefusal(str(exc)) from exc
    else:
        cand_path = Path(raw_cand).expanduser()
        if not cand_path.is_file():
            raise ActuatorRefusal(f"Candidate kernel file does not exist: {cand_path}")
        candidate_source = cand_path.read_text(encoding="utf-8")

    try:
        ref_fn = reference_python_op(args.op_family)
        specs = build_kernel_bench_catalog([args.op_family])
    except ValueError as exc:
        raise ActuatorRefusal(str(exc)) from exc

    parity_receipt_path = getattr(args, "parity_receipt", None)
    parity_doc: dict[str, Any]
    if parity_receipt_path:
        parity_doc = _load_and_validate_parity_receipt(str(parity_receipt_path))
    else:
        parity_doc = {
            "mode": "unverified",
            "status": "unverified",
            "num_prompts": 0,
            "matched_prompts": 0,
            "atol": None,
            "rtol": None,
            "top1_agreement": None,
            "dtype": specs[0].dtype,
            "note": "model-level prompt parity not yet measured; supply --parity-receipt to certify",
        }

    spec = specs[0]
    run_dir = Path(args.out).expanduser()
    run_dir.mkdir(parents=True, exist_ok=True)
    roofline_requested = bool(getattr(args, "roofline", False))
    roofline_measured_live = False
    roofline: Any
    if resolved_backend == "mlx_metal":
        from actuator.kernels.mlx_backend import (
            build_synthetic_metal_roofline,
            measure_metal_roofline,
            reference_mlx_source,
            verify_mlx_kernel,
            verify_mlx_negative_control,
        )

        if roofline_requested:
            try:
                roofline = measure_metal_roofline()
                roofline_measured_live = True
            except Exception:
                roofline = build_synthetic_metal_roofline()
        else:
            roofline = build_synthetic_metal_roofline()
        base_src = reference_mlx_source(args.op_family)
        case_specs: list[dict[str, Any]] = []
        skipped_stages: list[str] = []
    else:
        if roofline_requested and resolved_backend == "cuda_torch":
            try:
                roofline = measure_hbm_roofline(device_index=0)
                roofline_measured_live = True
            except Exception:
                roofline = build_synthetic_roofline(
                    gpu_name=f"Target-{args.gpu_arch}",
                    compute_capability=str(args.gpu_arch),
                    driver_version=str(args.driver_ver),
                )
        else:
            roofline = build_synthetic_roofline(
                gpu_name=f"Target-{args.gpu_arch}",
                compute_capability=str(args.gpu_arch),
                driver_version=str(args.driver_ver),
            )

        case_specs, skipped_stages = build_family_case_specs(
            spec,
            backend=resolved_backend,
            quick=False,
            timed_rounds=5,
        )
        base_src = (
            reference_torch_source(args.op_family)
            if resolved_backend == "cuda_torch"
            else reference_python_source(args.op_family)
        )

    if args.negative_control:
        if resolved_backend == "mlx_metal":
            neg_ok = verify_mlx_negative_control(
                args.op_family,
                roofline=roofline,
            )
        else:
            neg_ok = verify_negative_control(
                reference_fn=None if resolved_backend == "cuda_torch" else ref_fn,
                reference_source=base_src if resolved_backend == "cuda_torch" else None,
                op_family=args.op_family,
                bytes_touched=None,
                roofline=None if resolved_backend == "python_array" else roofline,
                case_specs=case_specs,
                isolation=args.isolation,
                backend=resolved_backend,
            )
        if not neg_ok:
            raise ActuatorRefusal("Negative-control witness failed to reject broken kernel.")

    # Execute DeterministicKnobAutotuner genuinely and cache verified winning knobs.
    autotuner = DeterministicKnobAutotuner(
        cache_dir=run_dir / "autotune_cache",
        knob_specs=DEFAULT_KNOB_SPECS,
        max_seconds=float(args.max_seconds),
    )
    cache_key = AutotuneCacheKey(
        model_sha=str(args.model_sha),
        gpu_arch=str(args.gpu_arch),
        driver_ver=str(args.driver_ver),
        op_family=args.op_family,
        shape_sig=spec.shape_label,
    )
    search_space = _infer_autotune_search_space(candidate_source)

    def _evaluate_candidate(
        src: str,
        knobs: dict[str, Any],
        *,
        require_neg: bool = False,
    ) -> Any:
        if resolved_backend == "mlx_metal":
            return verify_mlx_kernel(
                args.op_family,
                src,
                knobs=knobs,
                allowed_knobs=DEFAULT_KNOB_SPECS,
                roofline=roofline,
                baseline_source=base_src,
                require_negative_control=require_neg,
            )
        return verify_kernel_candidate(
            candidate_source=src,
            reference_fn=None if resolved_backend == "cuda_torch" else ref_fn,
            reference_source=base_src if resolved_backend == "cuda_torch" else None,
            op_family=args.op_family,
            bytes_touched=None,
            roofline=None if resolved_backend == "python_array" else roofline,
            knobs=knobs,
            allowed_knobs=DEFAULT_KNOB_SPECS,
            case_specs=case_specs,
            skipped_stages_override=skipped_stages,
            baseline_source=base_src,
            isolation=args.isolation,
            backend=resolved_backend,
            require_negative_control=require_neg,
        )

    autotune_res = autotuner.tune(
        cache_key=cache_key,
        search_space=search_space,
        evaluate_fn=lambda cfg: _evaluate_candidate(candidate_source, cfg),
    )
    chosen_knobs = autotune_res.best_knobs or {}

    proposer = ForkAndFlushProposer(
        run_dir=run_dir,
        run_id=run_dir.name or "kernel-opt",
        emmy_hook=EmmyPtxHook(),
    )

    def _verify_one(src: str) -> Any:
        return _evaluate_candidate(
            src,
            chosen_knobs,
            require_neg=bool(args.negative_control),
        )

    synth_report = proposer.run(
        op_family=args.op_family,
        task_id=spec.task_id,
        op_spec=spec.reference_torch_code,
        generator_fn=lambda _prompt, _idx: candidate_source,
        verify_fn=_verify_one,
        num_forks=1,
    )

    result_doc: dict[str, Any] = {
        "model_id": str(args.model_sha),
        "gpu_arch": str(args.gpu_arch),
        "backend": resolved_backend,
        "op_family": args.op_family,
        "cache_key": cache_key.as_dict(),
        "autotuner_cache_dir": str(autotuner.cache_dir),
        "autotune": autotune_res.as_dict(),
        "synthesis": synth_report.as_dict(),
        "optimization_class": OPTIMIZATION_CLASS_PARITY_PRESERVING,
        "parity": parity_doc,
        "verification_receipts": (
            [synth_report.best_receipt.as_dict()] if synth_report.best_receipt else []
        ),
        "roofline": roofline.as_dict(),
        "roofline_measure_d2d": roofline_requested,
        "roofline_measured_live": roofline_measured_live,
    }

    if synth_report.best_source:
        kernels_dir = run_dir / "kernels"
        kernels_dir.mkdir(parents=True, exist_ok=True)
        (kernels_dir / f"{args.op_family}.py").write_text(synth_report.best_source, encoding="utf-8")

    (run_dir / "kernel_opt_result.json").write_text(
        json.dumps(result_doc, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _emit_json(result_doc, None)
    return 0 if synth_report.passing_candidates > 0 else 2


def _cmd_export_kit(args: argparse.Namespace) -> int:
    source = Path(args.source).expanduser()
    if args.dry_run:
        kit_dir = source / "serving-kit" if (source / "serving-kit" / "manifest.json").is_file() else source
        ok, problems = verify_serving_kit(kit_dir)
        if not ok:
            print(json.dumps({"ok": False, "problems": problems}, indent=2), file=sys.stderr)
            return 2
        pf = preflight_serving_mode(
            kit_dir,
            mode_name=args.mode,
            extra_flags=args.extra_flag or (),
            target_gpu_arch=args.gpu_arch,
        )
        print(json.dumps(pf.as_dict(), indent=2))
        return 0 if pf.ok else 2

    if not args.out:
        raise ActuatorRefusal("`actuator kernel-opt export-kit` requires --out DIR unless --dry-run is set.")

    from actuator.cli.artifact import _export_kernel_kit_cli

    ns = argparse.Namespace(
        out=args.out,
        verbose=True,
        parity_receipt=getattr(args, "parity_receipt", None),
    )
    return _export_kernel_kit_cli(ns, source)


def run_kernel_opt_cli(args: argparse.Namespace) -> int:
    """Dispatch ``actuator kernel-opt <action>``."""
    action = getattr(args, "kernel_opt_action", None)
    if action == "profile":
        return _cmd_profile(args)
    if action == "bench":
        return _cmd_bench(args)
    if action == "optimize":
        return _cmd_optimize(args)
    if action == "export-kit":
        return _cmd_export_kit(args)
    raise ActuatorRefusal(
        "Specify a kernel-opt action: `actuator kernel-opt {profile|bench|optimize|export-kit}`."
    )


def run(args: argparse.Namespace) -> int:
    """Alias matching Actuator's subcommand module convention."""
    return run_kernel_opt_cli(args)
