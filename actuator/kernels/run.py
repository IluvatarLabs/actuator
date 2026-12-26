"""``kernel-opt`` as one capability: ``run(options, out_dir)``."""

from __future__ import annotations

import importlib.util
import json
import shutil
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any

from pydantic import BeforeValidator

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json, atomic_write_text
from actuator.recipes.schema.fields import Count, Positive, Text, Whole, option
from actuator.recipes.schema.options import NameList, one_of


@dataclass(frozen=True)
class KernelOptRunResult:
    artifacts: dict[str, Path] = field(default_factory=dict)
    facts: dict[str, Any] = field(default_factory=dict)
    files: dict[str, Path] = field(default_factory=dict)


def _measures(said: Any) -> Any:
    return said.get("measure_d2d", False) if isinstance(said, Mapping) else said


@dataclass(frozen=True)
class KernelOptOptions:
    action: Annotated[
        one_of("profile", "bench", "optimize", "export-kit") | None, option("What to do.")
    ] = None
    model: str = ""
    proxy_log: Annotated[str | None, option("Requests that a proxy recorded.")] = None
    events_json: Annotated[str | None, option("Events of a profiler.")] = None
    hidden_size: Annotated[Count, option("Width of the model.")] = 4096
    num_heads: Annotated[Count, option("Heads of a layer.")] = 32
    head_dim: Annotated[Count, option("Width of a head.")] = 128
    seq_len: int = 128
    device: Annotated[Whole, option("Which GPU.")] = 0
    roofline: Annotated[
        bool, BeforeValidator(_measures), option("Measure how fast this GPU could be.")
    ] = False
    families: Annotated[NameList | None, option("Kinds of kernel to test.")] = None
    list_tasks: Annotated[bool, option("Only list the tests.")] = False
    candidates_dir: Annotated[str | None, option("Folder with kernels to test.")] = None
    quick: Annotated[bool, option("Test less.")] = False
    backend: Annotated[Text, option("What runs the kernel.")] = "auto"
    isolation: Annotated[
        one_of("auto", "docker", "docker_gpu", "local", "subprocess_local"),
        option("How it is kept apart."),
    ] = "subprocess_local"
    op_family: Annotated[str, option("Kind of kernel to make.")] = ""
    target_families: Annotated[NameList, option("Several kinds of kernel to make.")] = ()
    candidate: Annotated[str, option("Kernel to start from.")] = "builtin"
    model_sha: Annotated[str, option("Version of the model it is for.")] = "default"
    gpu_arch: Annotated[str | None, option("Generation of the GPU it is for.")] = "sm_90"
    driver_ver: Annotated[str, option("Driver it is for.")] = "unknown"
    max_seconds: Annotated[Positive, option("Seconds it may take.")] = 60.0
    num_forks: int = 4
    shape_index: int = 0
    proposer_model: str | None = None
    negative_control: Annotated[bool, option("Also test a kernel that must fail.")] = False
    parity_receipt: Annotated[str | None, option("Proof that the model answers as before.")] = None
    source: Annotated[str, option("Kit to export.")] = ""
    dry_run: bool = False
    mode: str | None = None
    extra_flags: tuple[str, ...] = ()


def resolve_kernel_backend(requested: str) -> str:
    """Resolve kernel-opt backend: ``cuda_torch`` or ``mlx_metal`` (no CPU simulator)."""
    name = str(requested or "auto").strip().lower()
    if name in ("cuda_torch", "mlx_metal"):
        return name
    if name != "auto":
        raise ActuatorRefusal(
            f"Unsupported kernel_opt backend {requested!r}; expected auto, cuda_torch, or mlx_metal.",
            code="invalid_kernel_opt_backend",
        )
    from actuator.recipes.hardware import detect

    by_hardware = {"cuda": ("torch", "cuda_torch"), "mps": ("mlx", "mlx_metal")}
    module, backend = by_hardware.get(detect().kind, ("", ""))
    if module and importlib.util.find_spec(module) is not None:
        return backend
    raise ActuatorRefusal(
        "No supported GPU backend detected; kernel-opt requires CUDA or Apple Silicon MLX.",
        code="hardware_unsupported",
    )


def _write(out_dir: Path, name: str, doc: dict[str, Any], *, sort_keys: bool = True) -> Path:
    return atomic_write_json(
        out_dir / name, doc, indent=2, sort_keys=sort_keys, ensure_ascii=True, mode=0o644
    )


def _read(named: str, noun: str) -> Any:
    path = Path(named).expanduser()
    if not path.is_file():
        raise ActuatorRefusal(f"{noun} file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(f"Could not parse {noun[0].lower()}{noun[1:]} {path}: {exc}") from exc


def _profile(o: KernelOptOptions) -> dict[str, Any]:
    from actuator.kernels import profiler, roofline

    dims = {"hidden_size": o.hidden_size, "num_heads": o.num_heads, "head_dim": o.head_dim}
    traffic = None
    if o.proxy_log:
        try:
            traffic = profiler.capture_proxy_traffic_shapes(o.proxy_log, **dims)
        except (OSError, ValueError) as exc:
            raise ActuatorRefusal(f"Could not read proxy log {o.proxy_log}: {exc}") from exc
    if o.events_json or not o.model:
        events = _read(o.events_json, "Profiler events") if o.events_json else []
        rows = [e for e in events if isinstance(e, dict)] if isinstance(events, list) else []
        doc = profiler.aggregate_profile_events(rows, model_id=o.model, traffic_shapes=traffic)
    else:
        doc = profiler.profile_model(
            o.model, device=o.device, seq_len=o.seq_len, traffic_shapes=traffic, **dims
        )
    if o.roofline:
        try:
            bk = resolve_kernel_backend(o.backend)
            doc["roofline"] = roofline.measure_roofline(bk, device_index=o.device).as_dict()
        except Exception as exc:
            clocks = asdict(roofline.query_nvidia_smi_clocks(o.device))
            doc["roofline"] = {"available": False, "error": str(exc), "clock_snapshot": clocks}
    if doc["hotspots"]:
        return {**doc, "ok": True}
    return {**doc, "ok": False, "error": "no_hotspots_measured"}


def _bench(o: KernelOptOptions) -> dict[str, Any]:
    from actuator.kernels.verifier import verify_task
    from actuator.probes.envs.kernel_bench import KernelBenchEnvironment

    grading = bool(o.candidates_dir) and not o.list_tasks
    backend = resolve_kernel_backend(o.backend) if grading else o.backend
    try:
        env = KernelBenchEnvironment(families=o.families, isolation=o.isolation, backend=backend)
    except ValueError as exc:
        raise ActuatorRefusal(str(exc)) from exc
    if not grading:
        return {
            "environment": f"env:{env.name}",
            "backend": env._backend or "unavailable",
            "num_families": len({s.op_family for s in env.catalog}),
            "num_tasks": len(env.catalog),
            "tasks": [s.as_dict() for s in env.catalog],
        }
    folder = Path(o.candidates_dir).expanduser()
    if not folder.is_dir():
        raise ActuatorRefusal(f"Candidates directory does not exist: {folder}")

    def evaluator(source: str, spec: Any) -> Any:
        return verify_task(
            spec,
            source,
            backend=backend,
            isolation=o.isolation,
            quick=o.quick,
            require_negative_control=backend == "mlx_metal",
        )

    grades = []
    for task in env.tasks():
        paths = (folder / f"{n}.py" for n in (task.task_id, task.metadata["op_family"]))
        found = next((p for p in paths if p.is_file()), None)
        if found is not None:
            answer = f"```python\n{found.read_text(encoding='utf-8')}\n```"
            grades.append(env.grade(answer, task, evaluator=evaluator))
    summary = env.summarize_results(grades)
    return {**summary, "backend": backend, "grades": [g.as_dict() for g in grades]}


def _parity_doc(receipt: str | None, dtype: str) -> dict[str, Any]:
    from actuator.kernels.serving_kit import ParityDeclaration

    if not receipt:
        note = "model-level prompt parity not yet measured; supply --parity-receipt to certify"
        unverified = asdict(ParityDeclaration("unverified", dtype=dtype))
        return {**unverified, "status": "unverified", "note": note}
    raw = _read(receipt, "Parity receipt")
    if not isinstance(raw, dict):
        raise ActuatorRefusal(f"Parity receipt {receipt} must contain a JSON object.")
    declared = ParityDeclaration.from_mapping(raw)
    problems = declared.validate()
    if problems:
        raise ActuatorRefusal(f"Invalid parity receipt {receipt}: {'; '.join(problems)}")
    return asdict(declared)


def _optimize_family(
    o: KernelOptOptions, run_dir: Path, backend: str
) -> tuple[dict[str, Any], bool]:
    """Search, verify and tune one family's kernel: the result document, and whether one passed."""
    from actuator.kernels import synthesize
    from actuator.kernels.verifier import reference_source, verify_task
    from actuator.probes.envs.kernel_bench import build_kernel_bench_catalog

    kind, _, named = str(o.candidate or "builtin").strip().partition(":")
    try:
        catalog = build_kernel_bench_catalog([o.op_family])
        family = o.op_family if named.strip() in ("", "auto") else named.strip()
        seed = reference_source(family, backend) if kind == "builtin" else ""
    except ValueError as exc:
        raise ActuatorRefusal(str(exc)) from exc
    if not 0 <= o.shape_index < len(catalog):
        raise ActuatorRefusal(
            f"shape_index must be in [0, {len(catalog) - 1}], got {o.shape_index}"
        )
    spec = catalog[o.shape_index]
    if not seed:
        path = Path(o.candidate).expanduser()
        if not path.is_file():
            raise ActuatorRefusal(f"Candidate kernel file does not exist: {path}")
        seed = path.read_text(encoding="utf-8")
    parity = _parity_doc(o.parity_receipt, spec.dtype)
    run_dir.mkdir(parents=True, exist_ok=True)
    roof = None
    if o.roofline:
        from actuator.kernels.roofline import measure_roofline

        roof = measure_roofline(backend)

    def verify(source: str, **options: Any) -> Any:
        return verify_task(
            spec, source, backend=backend, isolation=o.isolation, roofline=roof, **options
        )

    best, receipt, synthesis = synthesize.synthesize(
        run_dir=run_dir,
        spec=spec,
        backend=backend,
        seed_source=seed,
        seed_is_builtin=kind == "builtin",
        proposer_model=o.proposer_model,
        verify=lambda source: verify(source, require_negative_control=o.negative_control),
        num_forks=max(1, int(o.num_forks)),
    )
    key = {
        "model_sha": str(o.model_sha),
        "gpu_arch": str(o.gpu_arch),
        "driver_ver": str(o.driver_ver),
        "op_family": o.op_family,
        "shape_sig": spec.shape_label,
    }
    cache_dir = run_dir / "autotune_cache"
    tuned = synthesize.autotune(
        key,
        best or seed,
        lambda knobs: verify(best or seed, knobs=knobs, allowed_knobs=synthesize.KNOBS),
        cache_dir=cache_dir,
        max_seconds=float(o.max_seconds),
    )
    doc = {
        "model_id": key["model_sha"],
        "gpu_arch": key["gpu_arch"],
        "backend": backend,
        "op_family": o.op_family,
        "cache_key": tuned["cache_key"],
        "autotuner_cache_dir": str(cache_dir),
        "autotune": tuned,
        "synthesis": synthesis,
        "optimization_class": "parity_preserving",
        "parity": parity,
        "verification_receipts": [receipt.as_dict()] if receipt else [],
        "roofline": roof.as_dict() if roof else None,
        "roofline_measure_d2d": o.roofline,
        "roofline_measured_live": roof is not None,
    }
    if best:
        atomic_write_text(run_dir / "kernels" / f"{o.op_family}.py", best)
    _write(run_dir, "kernel_opt_result.json", doc)
    return doc, best is not None


def _optimize(o: KernelOptOptions, out_dir: Path, backend: str) -> int:
    if o.op_family or len(o.target_families) < 2:
        family = o.op_family or "".join(o.target_families)
        return 0 if _optimize_family(replace(o, op_family=family), out_dir, backend)[1] else 2
    kernels = out_dir / "kernels"
    kernels.mkdir(parents=True, exist_ok=True)
    folder = Path(o.candidate).expanduser()
    docs: dict[str, dict[str, Any]] = {}
    for fam in o.target_families:
        candidate = o.candidate
        if candidate.partition(":")[0] != "builtin" and folder.is_dir():
            candidate = str(folder / f"{fam}.py")
            if not Path(candidate).is_file():
                raise ActuatorRefusal(
                    f"Kernel candidate dir {folder} is missing {fam}.py.",
                    code="kernel_opt_missing_candidate",
                )
        run_dir = out_dir / "families" / fam
        asked = replace(o, op_family=fam, candidate=candidate)
        docs[fam], passed = _optimize_family(asked, run_dir, backend)
        if not passed:
            return 2
        shutil.copyfile(run_dir / "kernels" / f"{fam}.py", kernels / f"{fam}.py")
    last = docs[o.target_families[-1]]
    same = ("model_id", "gpu_arch", "backend", "optimization_class", "parity", "roofline")
    combined = {
        **{k: last[k] for k in (*same, "roofline_measure_d2d", "roofline_measured_live")},
        "op_family": o.target_families[0],
        "op_families": list(o.target_families),
        "verification_receipts": [r for d in docs.values() for r in d["verification_receipts"]],
        "families": docs,
    }
    _write(out_dir, "kernel_opt_result.json", combined)
    return 0


def _preflight(o: KernelOptOptions) -> dict[str, Any]:
    from actuator.kernels.serving_kit import preflight_serving_mode, verify_serving_kit

    source = Path(o.source).expanduser()
    nested = source / "serving-kit"
    kit = nested if (nested / "manifest.json").is_file() else source
    ok, problems = verify_serving_kit(kit)
    if not ok:
        return {"ok": False, "problems": problems}
    return asdict(
        preflight_serving_mode(
            kit, mode_name=o.mode, extra_flags=o.extra_flags, target_gpu_arch=o.gpu_arch
        )
    )


def run(options: KernelOptOptions, out_dir: Path) -> KernelOptRunResult:
    """Run one kernel-opt action, writing only inside ``out_dir``."""
    from actuator.kernels.serving_kit import verify_serving_kit

    o = options
    facts: dict[str, Any] = {"action": o.action, "backend": None}
    files: dict[str, Path] = {}
    code = 0
    if o.action == "profile":
        doc = _profile(o)
        code = 0 if doc["ok"] else 2
        files["result"] = _write(out_dir, "profile.json", doc)
    elif o.action == "bench":
        doc = _bench(o)
        facts["backend"] = doc["backend"]
        files["result"] = _write(out_dir, "bench.json", doc)
    elif o.action == "optimize":
        facts["backend"] = resolve_kernel_backend(o.backend)
        code = _optimize(o, out_dir, facts["backend"])
        if (out_dir / "kernel_opt_result.json").is_file():
            files["result"] = out_dir / "kernel_opt_result.json"
    elif o.action == "export-kit" and o.dry_run:
        doc = _preflight(o)
        code = 0 if doc["ok"] else 2
        files["result"] = _write(out_dir, "preflight.json", doc, sort_keys=False)
        if set(doc) == {"ok", "problems"}:
            facts["kit_verification_failed"] = True
    elif o.action == "export-kit":
        from actuator.cli.commands.export_helpers import export_kernel_kit_cli

        args = SimpleNamespace(out=str(out_dir), verbose=True, parity_receipt=o.parity_receipt)
        code = export_kernel_kit_cli(args, Path(o.source).expanduser())
    else:
        raise ActuatorRefusal(
            "Specify a kernel-opt action: `actuator kernel-opt {profile|bench|optimize|export-kit}`."
        )
    kits = (out_dir / "serving-kit", out_dir) if code == 0 else ()
    sealed = (k for k in kits if (k / "manifest.json").is_file() and verify_serving_kit(k)[0])
    kit = next(sealed, None)
    artifacts = {"serving_kit": kit} if kit is not None else {}
    return KernelOptRunResult(artifacts, {**facts, "exit_code": code}, files)
