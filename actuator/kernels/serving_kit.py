"""Self-contained GPU kernel serving-kit builder, SHA-256 verifier, and preflight."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.io.atomic import atomic_write_text
from actuator.io.safe_tree import compute_tree_manifest, open_sealed, validate_relpath

PARITY_MODE_TOKEN_IDENTICAL = "token_identical"
PARITY_MODE_WITHIN_DTYPE_TOL = "within_dtype_tol"
OPTIMIZATION_CLASS_PARITY_PRESERVING = "parity_preserving"
OPTIMIZATION_CLASS_BOUNDED_LOSS = "bounded_loss"
_CLASSES = (OPTIMIZATION_CLASS_PARITY_PRESERVING, OPTIMIZATION_CLASS_BOUNDED_LOSS)
_TEMPLATES = Path(__file__).resolve().parent / "_kit_templates"
_PLUGIN_ENV = {"VLLM_PLUGINS": "actuator_kernel_kit"}
_VLLM_DTYPES = {
    "fp16": "float16",
    "half": "float16",
    "bf16": "bfloat16",
    "fp32": "float32",
    "float": "float32",
}


def _vllm_dtype(dtype: str) -> str:
    low = str(dtype or "bfloat16").strip().lower().removeprefix("torch.")
    return _VLLM_DTYPES.get(low, low)


def _norm_flags(flags: Sequence[str]) -> tuple[str, ...]:
    """vLLM flags with every ``--dtype`` value spelled the way vLLM spells it."""
    out: list[str] = []
    for flag in map(str, flags):
        name, eq, value = flag.partition("=")
        if out and out[-1] == "--dtype":
            out.append(_vllm_dtype(flag))
        else:
            out.append(f"--dtype={_vllm_dtype(value)}" if name == "--dtype" and eq else flag)
    return tuple(out)


def _gate_passed(receipt: Any) -> bool:
    return isinstance(receipt, Mapping) and bool(receipt.get("passed"))


@dataclass(frozen=True)
class ParityDeclaration:
    mode: str
    num_prompts: int = 0
    matched_prompts: int = 0
    atol: float | None = None
    rtol: float | None = None
    top1_agreement: float | None = None
    dtype: str = "bf16"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ParityDeclaration:
        given = {k: raw[k] for k in cls.__dataclass_fields__ if raw.get(k) is not None}
        counts = {k: int(given.get(k, 0)) for k in ("num_prompts", "matched_prompts")}
        return cls(**{"mode": "", **given, **counts})

    def validate(self) -> list[str]:
        if self.mode not in (PARITY_MODE_TOKEN_IDENTICAL, PARITY_MODE_WITHIN_DTYPE_TOL):
            return [f"invalid parity mode {self.mode!r}"]
        errs = [f"{self.mode} parity requires num_prompts >= 1"] if self.num_prompts < 1 else []
        if self.mode == PARITY_MODE_TOKEN_IDENTICAL:
            if self.matched_prompts != self.num_prompts:
                errs.append(f"{self.mode} requires matched_prompts == num_prompts")
            return errs
        if any(tol is None or tol < 0.0 for tol in (self.atol, self.rtol)):
            errs.append("within_dtype_tol requires non-negative atol and rtol")
        if self.top1_agreement is None or self.top1_agreement < 0.99:
            errs.append("within_dtype_tol requires top1_agreement >= 0.99")
        return errs


@dataclass(frozen=True)
class ServingModeSpec:
    name: str
    runtime: str = "vllm"
    optimization_class: str = OPTIMIZATION_CLASS_PARITY_PRESERVING
    vllm_flags: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    measured: bool = False
    measured_shapes: tuple[str, ...] = ()
    speedup_vs_stock: float | None = None


@dataclass(frozen=True)
class PreflightResult:
    ok: bool
    mode: str
    command: list[str]
    env: dict[str, str]
    problems: list[str] = field(default_factory=list)


def _passing_by_sha(receipts: Any) -> dict[str, Mapping[str, Any]]:
    if not receipts:
        raise ValueError(
            "build_serving_kit requires at least one parent-graded verification receipt"
        )
    by_sha: dict[str, Mapping[str, Any]] = {}
    for idx, rec in enumerate(receipts):
        if not isinstance(rec, Mapping) or rec.get("status") != "PASS" or not rec.get("correct"):
            raise ValueError(f"verification_receipts[{idx}] is not a verified PASS receipt")
        sha = str(rec.get("kernel_sha256") or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError(f"verification_receipts[{idx}] missing valid 64-hex kernel_sha256")
        by_sha[sha] = rec
    return by_sha


def _timed_on_device(rec: Mapping[str, Any]) -> bool:
    prefix = {"cuda_torch": "cuda", "mlx_metal": "mps"}.get(rec.get("backend"))
    if prefix is None or not str(rec.get("device")).startswith(prefix):
        return False
    timing = rec.get("timing") or {}
    us = timing.get("candidate_us") or 0.0
    return bool(timing.get("valid") and timing.get("timed_output_verified") and 0 < us < math.inf)


def _bind_kernels(
    kernels: Mapping[str, str], receipts: Any
) -> tuple[dict[str, str], dict[str, str], bool]:
    """Match each kernel to its passing receipt: sources and hashes by safe name, and whether
    every match also carries verified device timing."""
    by_sha = _passing_by_sha(receipts)
    sources: dict[str, str] = {}
    hashes: dict[str, str] = {}
    for op_name, source in sorted(kernels.items()):
        safe = re.sub(r"\W", "_", op_name.strip())
        sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if not safe or sha not in by_sha:
            raise ValueError(
                f"kernel {op_name!r} invalid or has no matching passing verification receipt"
            )
        family = str(by_sha[sha].get("op_family") or "").strip()
        if family and family not in (op_name.strip(), safe):
            raise ValueError(
                f"kernel {op_name!r} matched receipt for different op_family {family!r}"
            )
        sources[safe] = source
        hashes[safe] = sha
    return sources, hashes, all(_timed_on_device(by_sha[sha]) for sha in hashes.values())


def _reference(op_name: str) -> str | None:
    from actuator.kernels.verifier import reference_source

    try:
        return reference_source(op_name, "cuda_torch")
    except ValueError:
        return None


def _schema(source: str) -> str:
    """The operator schema, read off the reference (or the kernel): its required tensors in, and as
    many out as it returns."""
    by_name = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    fn = by_name.get("reference_torch") or by_name.get("run_kernel")
    if fn is None:
        return "(Tensor x) -> Tensor"
    names = [a.arg for a in fn.args.args[: len(fn.args.args) - len(fn.args.defaults)]] or ["x"]
    returned = (node.value for node in ast.walk(fn) if isinstance(node, ast.Return))
    count = max((len(v.elts) for v in returned if isinstance(v, ast.Tuple)), default=1)
    outputs = "Tensor" if count == 1 else f"({', '.join(['Tensor'] * count)})"
    return f"({', '.join(f'Tensor {n}' for n in names)}) -> {outputs}"


def _serving_modes(
    requested: Sequence[ServingModeSpec] | None, default: ServingModeSpec, *, gate: Any
) -> list[ServingModeSpec]:
    modes = requested or [default]
    for mode in modes:
        if mode.measured and not default.measured:
            raise ValueError(f"mode {mode.name!r} sets measured=True without verified timing")
        lossy = mode.optimization_class == OPTIMIZATION_CLASS_BOUNDED_LOSS
        if mode.optimization_class not in _CLASSES or (lossy and not _gate_passed(gate)):
            raise ValueError("serving mode has invalid optimization_class or missing quality_gate")
    return [
        replace(m, vllm_flags=_norm_flags(m.vllm_flags), env={**_PLUGIN_ENV, **m.env})
        for m in modes
    ]


def _json(doc: Mapping[str, Any]) -> str:
    return json.dumps(doc, indent=2, sort_keys=True) + "\n"


def _tree_sha256(entries: Mapping[str, Mapping[str, Any]]) -> str:
    body = "".join(f"{r}:{entries[r]['sha256']}:{entries[r]['bytes']}\n" for r in sorted(entries))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def build_serving_kit(
    destination: str | Path,
    *,
    model_id: str,
    gpu_arch: str,
    kernels: Mapping[str, str],
    verification_receipts: Sequence[Mapping[str, Any]],
    parity: ParityDeclaration,
    optimization_class: str = OPTIMIZATION_CLASS_PARITY_PRESERVING,
    quality_gate_receipt: Mapping[str, Any] | None = None,
    **options: Any,
) -> Path:
    """Build a SHA-256 sealed ``serving-kit/`` directory under ``destination``.

    Options: ``modes`` (``ServingModeSpec`` list), ``roofline``, and ``sglang_artifacts`` /
    ``llamacpp_artifacts`` (relative path to file content).
    """
    modes = options.pop("modes", None)
    roofline = options.pop("roofline", None)
    extra = {r: options.pop(f"{r}_artifacts", None) or {} for r in ("sglang", "llamacpp")}
    if options:
        raise TypeError(f"build_serving_kit() unexpected keyword(s): {', '.join(sorted(options))}")
    if not kernels or optimization_class not in _CLASSES:
        raise ValueError(
            "build_serving_kit requires non-empty kernels and valid optimization_class"
        )
    errs = parity.validate()
    if errs:
        raise ValueError(f"invalid parity declaration: {'; '.join(errs)}")
    lossy = optimization_class == OPTIMIZATION_CLASS_BOUNDED_LOSS
    if lossy and not _gate_passed(quality_gate_receipt):
        raise ValueError("bounded_loss requires quality_gate_receipt with passed=True")
    sources, hashes, timed = _bind_kernels(kernels, verification_receipts)
    default = ServingModeSpec(
        "bounded_loss_verified" if lossy else "parity_preserving_default",
        optimization_class=optimization_class,
        vllm_flags=("--dtype", _vllm_dtype(parity.dtype), "--enforce-eager"),
        measured=timed,
        measured_shapes=tuple(sources) if timed else (),
    )
    specs = _serving_modes(modes, default, gate=quality_gate_receipt)

    files = {f"kernels/{name}.py": source for name, source in sources.items()}
    schemas = {}
    for name, source in sources.items():
        reference = _reference(name)
        schemas[name] = _schema(reference or source)
        if reference:
            files[f"references/{name}.py"] = reference
    for target in (
        "kernels/registry.py",
        "vllm/actuator_kernel_kit/plugin.py",
        "vllm/launch.py",
        "vllm/pyproject.toml",
        "verify_serving.py",
    ):
        files[target] = (_TEMPLATES / Path(target).name).read_text(encoding="utf-8")
    filled = f"SCHEMAS = {json.dumps(schemas, indent=4)}"
    files["kernels/registry.py"] = files["kernels/registry.py"].replace("SCHEMAS = {}", filled, 1)
    files["kernels/__init__.py"] = ""
    files["vllm/actuator_kernel_kit/__init__.py"] = '"""Actuator verified GPU kernel plugin."""\n'
    for runtime, artifacts in extra.items():
        for rel, content in sorted(artifacts.items()):
            posix, err = validate_relpath(rel, label=f"{runtime} artifact")
            if posix is None:
                raise ValueError(err)
            files[f"{runtime}/{posix}"] = content
    base = {
        "schema_version": 1,
        "model_id": model_id,
        "gpu_arch": gpu_arch,
        "optimization_class": optimization_class,
        "parity": asdict(parity),
        "targets": ["vllm", *(runtime for runtime, artifacts in extra.items() if artifacts)],
    }
    receipt = {
        "created_at": datetime.now(UTC).isoformat(),
        "kernel_sha256_by_op": hashes,
        "roofline": roofline or None,
        "quality_gate_receipt": quality_gate_receipt or None,
        "verification_receipts": list(verification_receipts),
    }
    served = {"schema_version": 1, "default_mode": specs[0].name, "modes": list(map(asdict, specs))}
    files["modes.json"] = _json(served)
    files["receipt.json"] = _json({**base, **receipt})

    kit = Path(destination).expanduser() / "serving-kit"
    if kit.exists() or kit.is_symlink():
        raise FileExistsError(f"serving-kit destination already exists: {kit}")
    for rel, content in files.items():
        atomic_write_text(kit / rel, content)
    entries = compute_tree_manifest(kit, label="serving-kit")
    sealed = {"artifact_kind": "kernel_kit", "kit_sha256": _tree_sha256(entries), "files": entries}
    atomic_write_text(kit / "manifest.json", _json({**base, **sealed}))
    return kit


def _receipt_problems(kit: Path, lossy: bool, sealed: Mapping[str, Any]) -> list[str]:
    """Does the sealed receipt vouch for every sealed kernel (and for any accepted loss)?"""
    if "receipt.json" not in sealed:
        return ["Missing required receipt.json regular file in serving-kit"]
    try:
        rec = json.loads((kit / "receipt.json").read_text(encoding="utf-8"))
        by_sha = _passing_by_sha(rec["verification_receipts"])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return [f"Invalid receipt.json: {exc}"]
    problems = [
        f"Kernel {rel} has no matching passing verification receipt"
        for rel, entry in sorted(sealed.items())
        if re.fullmatch(r"kernels/(?!(__init__|registry)\.py$).*\.py", rel)
        and entry["sha256"] not in by_sha
    ]
    if lossy and not _gate_passed(rec.get("quality_gate_receipt")):
        problems.append("bounded_loss serving-kit is missing a passing quality_gate_receipt")
    return problems


def verify_serving_kit(kit_dir: str | Path) -> tuple[bool, list[str]]:
    """Verify per-file SHA-256, byte sizes, symlink/traversal safety, and receipt binding."""
    root = Path(kit_dir).expanduser()
    kit = open_sealed(root, name="manifest.json", label="serving-kit")
    manifest = kit.manifest
    if not manifest.get("files"):
        return False, kit.problems or ["manifest.json must contain a non-empty 'files' map"]

    problems = list(kit.problems)
    opt_class = manifest.get("optimization_class")
    if opt_class not in _CLASSES:
        problems.append(f"Invalid optimization_class in manifest: {opt_class!r}")
    if isinstance(manifest.get("parity"), Mapping):
        problems += ParityDeclaration.from_mapping(manifest["parity"]).validate()
    else:
        problems.append("manifest.json is missing 'parity' declaration")
    if manifest.get("kit_sha256") != _tree_sha256(kit.files):
        problems.append("kit_sha256 mismatch in manifest.json")
    extra = [r for r in kit.extra if not re.search(r"(^|/)__pycache__/|\.py[co]$", r)]
    problems += [f"Extra unmanifested file inside serving-kit: {r}" for r in extra]
    problems += _receipt_problems(root, opt_class == OPTIMIZATION_CLASS_BOUNDED_LOSS, kit.files)
    return not problems, problems


def preflight_serving_mode(
    kit_dir: str | Path,
    *,
    mode_name: str | None = None,
    extra_flags: Sequence[str] = (),
    target_gpu_arch: str | None = None,
) -> PreflightResult:
    """Validate serving-kit integrity and refuse unmeasured mode/flag combinations."""
    from actuator.runtime.vllm_server import build_vllm_serve_cmd

    root = Path(kit_dir).expanduser()
    ok, problems = verify_serving_kit(root)
    if not ok:
        return PreflightResult(False, mode_name or "", [], {}, problems)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    doc = json.loads((root / "modes.json").read_text(encoding="utf-8"))
    chosen = mode_name or doc["default_mode"]
    mode = next((m for m in doc["modes"] if m["name"] == chosen), None)
    if mode is None:
        return PreflightResult(False, chosen, [], {}, [f"unknown serving mode {chosen!r}"])
    if not mode["measured"]:
        problems.append(f"serving mode {chosen!r} is unmeasured")
    arch = str(manifest["gpu_arch"]).strip().lower()
    if target_gpu_arch and arch and target_gpu_arch.strip().lower() != arch:
        problems.append(f"GPU architecture mismatch: kit={arch!r}, target={target_gpu_arch!r}")
    flags = mode["vllm_flags"]
    unmeasured = [str(f) for f in extra_flags if str(f) not in flags]
    if unmeasured:
        problems.append(f"refusing unmeasured flag(s) {unmeasured!r} not in mode {chosen!r}")
    cmd, _, _ = build_vllm_serve_cmd(
        manifest["model_id"], entrypoint="vllm_serve", extra_args=flags
    )
    env = {**mode["env"], "ACTUATOR_KERNEL_KIT_DIR": str(root.resolve())}
    return PreflightResult(not problems, chosen, cmd, env, problems)
