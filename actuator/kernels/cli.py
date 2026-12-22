"""CLI surface for ``actuator kernel-opt`` (``profile | bench | optimize | export-kit``)."""

from __future__ import annotations

import argparse
import ast
import json
import logging
import sys
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.kernels.profiler import (
    aggregate_profile_events,
    capture_proxy_traffic_shapes,
    profile_model,
)
from actuator.kernels.proposer import (
    DEFAULT_KNOB_SPECS,
    AutotuneCacheKey,
    DeterministicKnobAutotuner,
    EmmyPtxHook,
    ForkAndFlushProposer,
    build_proposal_generator,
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
from actuator.kernels.verifier import verify_kernel_candidate, verify_negative_control

__all__ = [
    "COMMAND",
    "HELP",
    "add_arguments",
    "add_kernel_opt_subparser",
    "resolve_kernel_backend",
    "run",
    "run_kernel_opt_cli",
]

_LOG = logging.getLogger(__name__)
COMMAND = "kernel-opt"
HELP = (
    "profile hotspots, run env:kernel-bench, optimize GPU kernels, and export verified serving-kits"
)


def resolve_kernel_backend(requested: str) -> str:
    """Resolve kernel-opt backend (``auto`` -> ``cuda_torch`` -> ``mlx_metal`` -> ``python_array``)."""
    norm = str(requested or "auto").strip().lower()
    if norm in ("cuda_torch", "mlx_metal", "python_array"):
        return norm
    if norm == "auto":
        import importlib.util  # noqa: PLC0415

        from actuator.recipes.hardware import detect as _detect_hw  # noqa: PLC0415

        hw = _detect_hw().kind
        if hw == "cuda" and importlib.util.find_spec("torch") is not None:
            return "cuda_torch"
        if hw == "mps" and importlib.util.find_spec("mlx") is not None:
            return "mlx_metal"
        return "python_array"
    raise ActuatorRefusal(
        (
            f"Unsupported kernel_opt backend {requested!r}; expected auto, cuda_torch, "
            "mlx_metal, or python_array."
        ),
        code="invalid_kernel_opt_backend",
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach ``profile``, ``bench``, ``optimize``, and ``export-kit`` subcommands."""
    sub = parser.add_subparsers(dest="kernel_opt_action", metavar="ACTION")

    p_prof = sub.add_parser(
        "profile", help="profile model hotspots with Amdahl tiers or proxy shapes"
    )
    p_prof.add_argument("--model", default="", help="Model ID or checkpoint path")
    p_prof.add_argument(
        "--proxy-log", default=None, metavar="FILE", help="Proxy SQLite or JSONL log"
    )
    p_prof.add_argument(
        "--events-json", default=None, metavar="FILE", help="Recorded profiler events JSON"
    )
    p_prof.add_argument("--hidden-size", type=int, default=4096)
    p_prof.add_argument("--num-heads", type=int, default=32)
    p_prof.add_argument("--head-dim", type=int, default=128)
    p_prof.add_argument("--seq-len", type=int, default=128)
    p_prof.add_argument("--roofline", action="store_true")
    p_prof.add_argument("--device", type=int, default=0)
    p_prof.add_argument("--out", default=None, metavar="FILE")

    p_bench = sub.add_parser(
        "bench", help="inspect or evaluate the 15-family env:kernel-bench suite"
    )
    p_bench.add_argument("--families", default=None)
    p_bench.add_argument("--list", dest="list_tasks", action="store_true")
    p_bench.add_argument("--candidates-dir", default=None, metavar="DIR")
    p_bench.add_argument(
        "--isolation",
        default="subprocess_local",
        choices=("auto", "docker_gpu", "subprocess_local"),
    )
    p_bench.add_argument(
        "--backend", default="auto", choices=("auto", "python_array", "cuda_torch", "mlx_metal")
    )
    p_bench.add_argument("--quick", action="store_true")
    p_bench.add_argument("--out", default=None, metavar="FILE")

    p_opt = sub.add_parser(
        "optimize", help="run multi-fork kernel synthesis + deterministic knob autotune"
    )
    p_opt.add_argument("--op-family", required=True)
    p_opt.add_argument("--candidate", default="builtin", metavar="FILE")
    p_opt.add_argument("--model-sha", default="default")
    p_opt.add_argument("--gpu-arch", default="sm_90")
    p_opt.add_argument("--driver-ver", default="unknown")
    p_opt.add_argument("--out", required=True, metavar="DIR")
    p_opt.add_argument("--max-seconds", type=float, default=60.0)
    p_opt.add_argument("--num-forks", type=int, default=4)
    p_opt.add_argument("--shape-index", type=int, default=0)
    p_opt.add_argument("--proposer-model", default=None)
    p_opt.add_argument(
        "--isolation",
        default="subprocess_local",
        choices=("auto", "docker_gpu", "subprocess_local"),
    )
    p_opt.add_argument(
        "--backend", default="auto", choices=("auto", "python_array", "cuda_torch", "mlx_metal")
    )
    p_opt.add_argument("--negative-control", action="store_true")
    p_opt.add_argument("--roofline", action="store_true")
    p_opt.add_argument("--parity-receipt", default=None, metavar="FILE")

    p_kit = sub.add_parser(
        "export-kit", help="build, verify, or dry-run preflight a GPU kernel serving-kit"
    )
    p_kit.add_argument("source")
    p_kit.add_argument("--out", default=None, metavar="DIR")
    p_kit.add_argument("--dry-run", action="store_true")
    p_kit.add_argument("--mode", default=None)
    p_kit.add_argument("--extra-flag", action="append", default=[])
    p_kit.add_argument("--gpu-arch", default=None)
    p_kit.add_argument("--parity-receipt", default=None, metavar="FILE")


def add_kernel_opt_subparser(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(COMMAND, help=HELP)
    add_arguments(parser)
    parser.set_defaults(_handler=run_kernel_opt_cli)
    return parser


def _emit_json(
    payload: dict[str, Any], out_path: str | None, *, default_name: str = "profile.json"
) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if out_path:
        dest = Path(out_path).expanduser()
        if dest.exists() and dest.is_dir():
            dest = dest / default_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
    print(text, end="")


def _infer_autotune_search_space(source: str) -> dict[str, list[int]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run_kernel":
            if node.args.kwarg is not None:
                return {"num_warps": [4, 8], "num_stages": [1, 2]}
            accepted = {a.arg for a in (*node.args.args, *node.args.kwonlyargs)}
            return {
                k: [int(v) for v in s.allowed_values[:2]]
                for k, s in DEFAULT_KNOB_SPECS.items()
                if k in accepted and s.allowed_values
            }
    return {}


def _load_and_validate_parity_receipt(path_str: str) -> dict[str, Any]:
    p = Path(path_str).expanduser()
    if not p.is_file():
        raise ActuatorRefusal(f"Parity receipt file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ActuatorRefusal(f"Could not parse parity receipt {p}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ActuatorRefusal(f"Parity receipt {p} must contain a JSON object.")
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
        raise ActuatorRefusal(f"Invalid parity receipt {p}: {'; '.join(errs)}")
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
            raise ActuatorRefusal(f"Could not read proxy log {args.proxy_log}: {exc}") from exc

    model_id = str(args.model or "").strip()
    if args.events_json:
        ev_path = Path(args.events_json).expanduser()
        if not ev_path.is_file():
            raise ActuatorRefusal(f"Profiler events file not found: {ev_path}")
        loaded = json.loads(ev_path.read_text(encoding="utf-8"))
        report = aggregate_profile_events(
            [e for e in loaded if isinstance(e, dict)] if isinstance(loaded, list) else [],
            model_id=model_id,
            traffic_shapes=traffic,
        )
    elif model_id:
        report = profile_model(
            model_id,
            device=int(getattr(args, "device", 0)),
            seq_len=int(getattr(args, "seq_len", 128)),
            traffic_shapes=traffic,
            hidden_size=int(args.hidden_size),
            num_heads=int(args.num_heads),
            head_dim=int(args.head_dim),
        )
    else:
        report = aggregate_profile_events([], model_id="", traffic_shapes=traffic)

    payload: dict[str, Any] = report.as_dict()
    if args.roofline:
        try:
            payload["roofline"] = measure_hbm_roofline(device_index=int(args.device)).as_dict()
        except Exception as exc:
            payload["roofline"] = {
                "available": False,
                "error": str(exc),
                "clock_snapshot": query_nvidia_smi_clocks(device_index=int(args.device)).as_dict(),
            }
    if not report.hotspots:
        payload.update(ok=False, error="no_hotspots_measured")
        _emit_json(payload, args.out)
        print(
            (
                "Error: kernel-opt profile measured 0 hotspots. Pass --model <id> or "
                "--events-json <file>."
            ),
            file=sys.stderr,
        )
        return 2
    payload["ok"] = True
    _emit_json(payload, args.out)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    backend = resolve_kernel_backend(getattr(args, "backend", "auto"))
    families = [f.strip() for f in args.families.split(",") if f.strip()] if args.families else None
    from actuator.probes.envs.kernel_bench import KernelBenchEnvironment  # noqa: PLC0415

    try:
        env = KernelBenchEnvironment(families=families, isolation=args.isolation, backend=backend)
    except ValueError as exc:
        raise ActuatorRefusal(str(exc)) from exc
    if args.list_tasks or not args.candidates_dir:
        _emit_json(
            {
                "environment": f"env:{env.name}",
                "backend": backend,
                "num_families": len({s.op_family for s in env.catalog}),
                "num_tasks": len(env.catalog),
                "tasks": [s.as_dict() for s in env.catalog],
            },
            args.out,
            default_name="bench.json",
        )
        return 0
    cand_dir = Path(args.candidates_dir).expanduser()
    if not cand_dir.is_dir():
        raise ActuatorRefusal(f"Candidates directory does not exist: {cand_dir}")

    evaluator = None
    if backend == "mlx_metal":
        from actuator.kernels.mlx_backend import verify_mlx_kernel  # noqa: PLC0415

        fam_idx = {}
        counts = {}
        for item in env.catalog:
            fam_idx[item.task_id] = counts.get(item.op_family, 0)
            counts[item.op_family] = fam_idx[item.task_id] + 1
        evaluator = lambda src, sp: verify_mlx_kernel(
            sp.op_family, src, shape_index=fam_idx.get(sp.task_id, 0), quick=bool(args.quick)
        )

    grades = []
    for task in env.tasks():
        cf = cand_dir / f"{task.task_id}.py"
        if not cf.is_file():
            cf = cand_dir / f"{task.metadata.get('op_family') or ''}.py"
        if cf.is_file():
            grades.append(
                env.grade(
                    f"```python\n{cf.read_text(encoding='utf-8')}\n```",
                    task,
                    evaluator=evaluator,
                    quick=bool(args.quick),
                )
            )
    summary = env.summarize_results(grades)
    summary.update(backend=backend, grades=[g.as_dict() for g in grades])
    _emit_json(summary, args.out, default_name="bench.json")
    return 0


def _resolve_seed_candidate(raw_cand: str, op_family: str, backend: str) -> tuple[str, bool]:
    cand = str(raw_cand or "builtin").strip()
    if cand == "builtin" or cand.startswith("builtin:"):
        fam = cand.split(":", 1)[1].strip() if ":" in cand else ""
        fam = op_family if (not fam or fam == "auto") else fam
        from actuator.probes.envs.kernel_bench import (
            reference_python_source,
            reference_torch_source,
        )  # noqa: PLC0415

        try:
            if backend == "cuda_torch":
                return reference_torch_source(fam), True
            if backend == "mlx_metal":
                from actuator.kernels.mlx_backend import reference_mlx_source  # noqa: PLC0415

                return reference_mlx_source(fam), True
            return reference_python_source(fam), True
        except ValueError as exc:
            raise ActuatorRefusal(str(exc)) from exc
    p = Path(cand).expanduser()
    if not p.is_file():
        raise ActuatorRefusal(f"Candidate kernel file does not exist: {p}")
    return p.read_text(encoding="utf-8"), False


def _setup_optimize_runtime(args: argparse.Namespace, spec: Any, backend: str) -> dict[str, Any]:
    from actuator.probes.envs.kernel_bench import (
        build_family_case_specs,
        reference_python_op,
        reference_python_source,
        reference_torch_source,
    )  # noqa: PLC0415

    roof_req = bool(getattr(args, "roofline", False))
    roof_live = False
    if backend == "mlx_metal":
        from actuator.kernels.mlx_backend import (
            build_synthetic_metal_roofline,
            measure_metal_roofline,
            reference_mlx_source,
        )  # noqa: PLC0415

        try:
            roof, roof_live = (
                (measure_metal_roofline(), True)
                if roof_req
                else (build_synthetic_metal_roofline(), False)
            )
        except Exception as exc:
            _LOG.warning("Live Metal roofline failed; using synthetic fallback: %s", exc)
            roof = build_synthetic_metal_roofline()
        return {
            "roofline": roof,
            "roofline_live": roof_live,
            "base_src": reference_mlx_source(args.op_family),
            "ref_fn": None,
            "cases": [],
            "skipped": [],
        }

    synth = lambda: build_synthetic_roofline(
        gpu_name=f"Target-{args.gpu_arch}",
        compute_capability=str(args.gpu_arch),
        driver_version=str(args.driver_ver),
    )
    try:
        roof, roof_live = (
            (measure_hbm_roofline(device_index=0), True)
            if (roof_req and backend == "cuda_torch")
            else (synth(), False)
        )
    except Exception as exc:
        _LOG.warning("Live HBM roofline failed; using synthetic fallback: %s", exc)
        roof = synth()
    cases, skipped = build_family_case_specs(spec, backend=backend, quick=False, timed_rounds=5)
    base_src = (
        reference_torch_source(args.op_family)
        if backend == "cuda_torch"
        else reference_python_source(args.op_family)
    )
    return {
        "roofline": roof,
        "roofline_live": roof_live,
        "base_src": base_src,
        "ref_fn": reference_python_op(args.op_family),
        "cases": cases,
        "skipped": skipped,
    }


def _cmd_optimize(args: argparse.Namespace) -> int:
    backend = resolve_kernel_backend(getattr(args, "backend", "auto"))
    from actuator.probes.envs.kernel_bench import build_kernel_bench_catalog  # noqa: PLC0415

    try:
        catalog = build_kernel_bench_catalog([args.op_family])
        s_idx = int(getattr(args, "shape_index", 0))
        if s_idx < 0 or s_idx >= len(catalog):
            raise ValueError(f"shape_index must be in [0, {len(catalog) - 1}], got {s_idx}")
        spec = catalog[s_idx]
    except ValueError as exc:
        raise ActuatorRefusal(str(exc)) from exc
    seed_src, is_builtin = _resolve_seed_candidate(
        getattr(args, "candidate", "builtin"), args.op_family, backend
    )
    p_path = getattr(args, "parity_receipt", None)
    parity_doc = (
        _load_and_validate_parity_receipt(str(p_path))
        if p_path
        else {
            "mode": "unverified",
            "status": "unverified",
            "num_prompts": 0,
            "matched_prompts": 0,
            "atol": None,
            "rtol": None,
            "top1_agreement": None,
            "dtype": spec.dtype,
            "note": (
                "model-level prompt parity not yet measured; supply --parity-receipt to certify"
            ),
        }
    )
    run_dir = Path(args.out).expanduser()
    run_dir.mkdir(parents=True, exist_ok=True)
    rt = _setup_optimize_runtime(args, spec, backend)

    if args.negative_control:
        if backend == "mlx_metal":
            from actuator.kernels.mlx_backend import verify_mlx_negative_control  # noqa: PLC0415

            neg_ok = verify_mlx_negative_control(args.op_family, roofline=rt["roofline"])
        else:
            neg_ok = verify_negative_control(
                reference_fn=None if backend == "cuda_torch" else rt["ref_fn"],
                reference_source=rt["base_src"] if backend == "cuda_torch" else None,
                op_family=args.op_family,
                bytes_touched=None,
                roofline=None if backend == "python_array" else rt["roofline"],
                case_specs=rt["cases"],
                isolation=args.isolation,
                backend=backend,
            )
        if not neg_ok:
            raise ActuatorRefusal("Negative-control witness failed to reject broken kernel.")

    def _eval(src: str, knobs: dict[str, Any], *, req_neg: bool = False) -> Any:
        if backend == "mlx_metal":
            from actuator.kernels.mlx_backend import verify_mlx_kernel  # noqa: PLC0415

            return verify_mlx_kernel(
                args.op_family,
                src,
                knobs=knobs,
                allowed_knobs=DEFAULT_KNOB_SPECS,
                roofline=rt["roofline"],
                baseline_source=rt["base_src"],
                require_negative_control=req_neg,
            )
        return verify_kernel_candidate(
            candidate_source=src,
            reference_fn=None if backend == "cuda_torch" else rt["ref_fn"],
            reference_source=rt["base_src"] if backend == "cuda_torch" else None,
            op_family=args.op_family,
            bytes_touched=None,
            roofline=None if backend == "python_array" else rt["roofline"],
            knobs=knobs,
            allowed_knobs=DEFAULT_KNOB_SPECS,
            case_specs=rt["cases"],
            skipped_stages_override=rt["skipped"],
            baseline_source=rt["base_src"],
            isolation=args.isolation,
            backend=backend,
            require_negative_control=req_neg,
        )

    proposer = ForkAndFlushProposer(
        run_dir=run_dir, run_id=run_dir.name or "kernel-opt", emmy_hook=EmmyPtxHook()
    )
    synth = proposer.run(
        op_family=args.op_family,
        task_id=spec.task_id,
        op_spec=spec.reference_torch_code,
        generator_fn=build_proposal_generator(
            op_family=args.op_family,
            backend=backend,
            seed_source=seed_src,
            proposer_model=getattr(args, "proposer_model", None),
            seed_is_builtin=is_builtin,
        ),
        verify_fn=lambda s: _eval(s, {}, req_neg=bool(args.negative_control)),
        num_forks=max(1, int(getattr(args, "num_forks", 4))),
    )
    win_src = synth.best_source or seed_src
    tuner = DeterministicKnobAutotuner(
        cache_dir=run_dir / "autotune_cache",
        knob_specs=DEFAULT_KNOB_SPECS,
        max_seconds=float(args.max_seconds),
    )
    ckey = AutotuneCacheKey(
        str(args.model_sha),
        str(args.gpu_arch),
        str(args.driver_ver),
        args.op_family,
        spec.shape_label,
    )
    at_res = tuner.tune(
        cache_key=ckey,
        search_space=_infer_autotune_search_space(win_src),
        evaluate_fn=lambda cfg: _eval(win_src, dict(cfg)),
    )

    result_doc = {
        "model_id": str(args.model_sha),
        "gpu_arch": str(args.gpu_arch),
        "backend": backend,
        "op_family": args.op_family,
        "cache_key": ckey.as_dict(),
        "autotuner_cache_dir": str(tuner.cache_dir),
        "autotune": at_res.as_dict(),
        "synthesis": synth.as_dict(),
        "optimization_class": OPTIMIZATION_CLASS_PARITY_PRESERVING,
        "parity": parity_doc,
        "verification_receipts": [synth.best_receipt.as_dict()] if synth.best_receipt else [],
        "roofline": rt["roofline"].as_dict(),
        "roofline_measure_d2d": bool(getattr(args, "roofline", False)),
        "roofline_measured_live": rt["roofline_live"],
    }
    if synth.best_source:
        (run_dir / "kernels").mkdir(parents=True, exist_ok=True)
        (run_dir / "kernels" / f"{args.op_family}.py").write_text(
            synth.best_source, encoding="utf-8"
        )
    (run_dir / "kernel_opt_result.json").write_text(
        json.dumps(result_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _emit_json(result_doc, None)
    return 0 if synth.passing_candidates > 0 else 2


def _cmd_export_kit(args: argparse.Namespace) -> int:
    source = Path(args.source).expanduser()
    if args.dry_run:
        kit_dir = (
            source / "serving-kit"
            if (source / "serving-kit" / "manifest.json").is_file()
            else source
        )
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
        raise ActuatorRefusal(
            "`actuator kernel-opt export-kit` requires --out DIR unless --dry-run is set."
        )
    from actuator.cli.artifact import _export_kernel_kit_cli  # noqa: PLC0415

    return _export_kernel_kit_cli(
        argparse.Namespace(
            out=args.out, verbose=True, parity_receipt=getattr(args, "parity_receipt", None)
        ),
        source,
    )


def run_kernel_opt_cli(args: argparse.Namespace) -> int:
    """Dispatch ``actuator kernel-opt <action>``."""
    handlers = {
        "profile": _cmd_profile,
        "bench": _cmd_bench,
        "optimize": _cmd_optimize,
        "export-kit": _cmd_export_kit,
    }
    action = getattr(args, "kernel_opt_action", None)
    if action in handlers:
        return handlers[action](args)
    raise ActuatorRefusal(
        "Specify a kernel-opt action: `actuator kernel-opt {profile|bench|optimize|export-kit}`."
    )


def run(args: argparse.Namespace) -> int:
    return run_kernel_opt_cli(args)
