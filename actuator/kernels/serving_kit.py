"""Self-contained GPU kernel serving-kit builder, SHA-256 verifier, and preflight."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import posixpath
import stat
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

__all__ = [
    "OPTIMIZATION_CLASS_BOUNDED_LOSS",
    "OPTIMIZATION_CLASS_PARITY_PRESERVING",
    "PARITY_MODE_TOKEN_IDENTICAL",
    "PARITY_MODE_WITHIN_DTYPE_TOL",
    "ParityDeclaration",
    "PreflightResult",
    "ServingModeSpec",
    "build_serving_kit",
    "normalize_vllm_dtype",
    "preflight_serving_mode",
    "verify_serving_kit",
]

PARITY_MODE_TOKEN_IDENTICAL = "token_identical"
PARITY_MODE_WITHIN_DTYPE_TOL = "within_dtype_tol"
OPTIMIZATION_CLASS_PARITY_PRESERVING = "parity_preserving"
OPTIMIZATION_CLASS_BOUNDED_LOSS = "bounded_loss"
_ALLOWED_PARITY_MODES = frozenset({PARITY_MODE_TOKEN_IDENTICAL, PARITY_MODE_WITHIN_DTYPE_TOL})
_ALLOWED_OPT_CLASSES = frozenset(
    {OPTIMIZATION_CLASS_PARITY_PRESERVING, OPTIMIZATION_CLASS_BOUNDED_LOSS}
)
_TEMPLATES_DIR = Path(__file__).resolve().parent / "_kit_templates"
_VLLM_DTYPE_MAP = {
    "fp16": "float16",
    "float16": "float16",
    "half": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp32": "float32",
    "float32": "float32",
    "float": "float32",
    "auto": "auto",
}
_KNOWN_OP_SIGNATURES: dict[str, tuple[tuple[str, ...], int, str]] = {
    "dequantize_g64": (("qweight", "scales"), 1, "dequantize_g64"),
    "quantize_g64": (("weight",), 2, "quantize_g64"),
    "topk8": (("logits",), 2, "topk8"),
    "kv_append": (("kv_cache", "new_kv", "slot_indices"), 1, "like_first"),
    "gemv": (("x", "weight"), 1, "gemv"),
    "gemm": (("a", "b"), 1, "gemm"),
    "softmax": (("x",), 1, "like_first"),
    "rope": (("x", "cos", "sin"), 1, "like_first"),
    "causal_attn": (("q", "k", "v"), 1, "like_first"),
    "gelu_tanh": (("x",), 1, "like_first"),
    "scale_add": (("x", "y"), 1, "like_first"),
    "silu_mul": (("gate", "up"), 1, "like_first"),
    "vec_dot": (("a", "b"), 1, "vec_dot"),
    "rmsnorm": (("x", "weight"), 1, "like_first"),
    "layernorm": (("x", "weight", "bias"), 1, "like_first"),
}


def normalize_vllm_dtype(dtype: str) -> str:
    key = str(dtype or "bfloat16").strip().lower().removeprefix("torch.")
    return _VLLM_DTYPE_MAP.get(key, key)


def _normalize_vllm_flags(flags: Sequence[str]) -> tuple[str, ...]:
    raw = [str(f) for f in flags]
    out = []
    i = 0
    while i < len(raw):
        tok = raw[i]
        if tok == "--dtype" and i + 1 < len(raw):
            out.extend(["--dtype", normalize_vllm_dtype(raw[i + 1])])
            i += 2
        elif tok.startswith("--dtype="):
            out.append(f"--dtype={normalize_vllm_dtype(tok.split('=', 1)[1])}")
            i += 1
        else:
            out.append(tok)
            i += 1
    return tuple(out)


def _receipt_has_verified_timing(rec: Mapping[str, Any]) -> bool:
    if rec.get("status") != "PASS" or not rec.get("correct"):
        return False
    if str(rec.get("backend") or "").strip().lower() != "cuda_torch" or not str(
        rec.get("device") or ""
    ).strip().lower().startswith("cuda"):
        return False
    tm = rec.get("timing")
    if not isinstance(tm, Mapping) or not tm.get("valid") or not tm.get("timed_output_verified"):
        return False
    cu = tm.get("candidate_us")
    return (
        isinstance(cu, (int, float))
        and not isinstance(cu, bool)
        and math.isfinite(float(cu))
        and float(cu) > 0.0
    )


def _index_verified_receipts_by_sha(
    receipts: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    if not receipts:
        raise ValueError(
            "build_serving_kit requires at least one parent-graded verification receipt"
        )
    by_sha: dict[str, Mapping[str, Any]] = {}
    for idx, rec in enumerate(receipts):
        if not isinstance(rec, Mapping) or rec.get("status") != "PASS" or not rec.get("correct"):
            raise ValueError(f"verification_receipts[{idx}] is not a verified PASS receipt")
        sha = str(rec.get("kernel_sha256") or "").strip().lower()
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError(
                f"verification_receipts[{idx}] is missing a valid 64-hex kernel_sha256 binding"
            )
        by_sha[sha] = rec
    return by_sha


@dataclass(frozen=True)
class ParityDeclaration:
    mode: str
    num_prompts: int = 0
    matched_prompts: int = 0
    atol: float | None = None
    rtol: float | None = None
    top1_agreement: float | None = None
    dtype: str = "bf16"

    def validate(self) -> list[str]:
        if self.mode not in _ALLOWED_PARITY_MODES:
            return [
                f"invalid parity mode {self.mode!r}; must be one of {sorted(_ALLOWED_PARITY_MODES)}"
            ]
        errs = [f"{self.mode} parity requires num_prompts >= 1"] if self.num_prompts < 1 else []
        if self.mode == PARITY_MODE_TOKEN_IDENTICAL and self.matched_prompts != self.num_prompts:
            errs.append(
                (
                    f"{self.mode} parity requires matched_prompts == num_prompts ("
                    f"{self.matched_prompts} != {self.num_prompts})"
                )
            )
        elif self.mode == PARITY_MODE_WITHIN_DTYPE_TOL:
            if self.atol is None or self.atol < 0.0:
                errs.append("within_dtype_tol parity requires non-negative atol")
            if self.rtol is None or self.rtol < 0.0:
                errs.append("within_dtype_tol parity requires non-negative rtol")
            if self.top1_agreement is None or self.top1_agreement < 0.99:
                errs.append(
                    (
                        "within_dtype_tol parity requires top1_agreement >= 0.99, got "
                        f"{self.top1_agreement!r}"
                    )
                )
        return errs

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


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

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["vllm_flags"], d["measured_shapes"] = list(self.vllm_flags), list(self.measured_shapes)
        return d


@dataclass(frozen=True)
class PreflightResult:
    ok: bool
    mode: str
    command: list[str]
    env: dict[str, str]
    problems: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _validate_relpath(rel: Any) -> tuple[PurePosixPath | None, str | None]:
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel:
        return None, f"Invalid serving-kit manifest path: {rel!r}"
    norm = posixpath.normpath(rel)
    if norm in {".", ".."} or norm.startswith("../") or norm != rel:
        return None, f"Path traversal or non-normalized path in manifest: {rel!r}"
    posix = PurePosixPath(rel)
    return (
        (None, f"Unsafe path component in manifest: {rel!r}")
        if any(p in {"", ".", ".."} for p in posix.parts)
        else (posix, None)
    )


def _infer_op_signature(op_name: str, source: str) -> dict[str, Any]:
    if op_name in _KNOWN_OP_SIGNATURES:
        inputs, n_out, fkind = _KNOWN_OP_SIGNATURES[op_name]
    else:
        inputs = ("x",)
        n_out = 1
        try:
            tree = ast.parse(source)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == "run_kernel":
                    pos = [a.arg for a in node.args.args]
                    req = pos[: len(pos) - len(node.args.defaults)] if node.args.defaults else pos
                    clean = tuple(a for a in req if a.isidentifier())
                    if clean:
                        inputs = clean
                    for sub in ast.walk(node):
                        if (
                            isinstance(sub, ast.Return)
                            and isinstance(sub.value, ast.Tuple)
                            and len(sub.value.elts) >= 2
                        ):
                            n_out = len(sub.value.elts)
                            break
                    break
        fkind = "like_first_tuple" if n_out > 1 else "like_first"
    in_s = ", ".join(f"Tensor {n}" for n in inputs)
    out_s = "Tensor" if n_out == 1 else "(" + ", ".join("Tensor" for _ in range(n_out)) + ")"
    return {
        "inputs": list(inputs),
        "num_outputs": int(n_out),
        "schema": f"({in_s}) -> {out_s}",
        "fake_kind": fkind,
    }


def _render_kernel_registry_py(
    op_modules: Sequence[tuple[str, str]], op_signatures: Mapping[str, Mapping[str, Any]]
) -> str:
    raw = (_TEMPLATES_DIR / "registry.py").read_text(encoding="utf-8")
    entries = ", ".join(f"{op!r}: {mod!r}" for op, mod in op_modules)
    sig_json = json.dumps(
        {op: dict(op_signatures[op]) for op, _ in op_modules}, indent=2, sort_keys=True
    )
    return raw.replace("OP_MODULES = {}", f"OP_MODULES = {{{entries}}}", 1).replace(
        "OP_SIGNATURES = {}", f"OP_SIGNATURES = {sig_json}", 1
    )


def _render_vllm_pyproject_toml() -> str:
    return textwrap.dedent(
        """\
        [build-system]
        requires = ["setuptools>=61.0"]
        build-backend = "setuptools.build_meta"

        [project]
        name = "actuator-kernel-kit"
        version = "0.1.0"
        description = "Verified Actuator custom GPU kernel general plugin for vLLM"
        requires-python = ">=3.10"

        [project.entry-points."vllm.general_plugins"]
        actuator_kernel_kit = "actuator_kernel_kit.plugin:register"

        [tool.setuptools.packages.find]
        where = ["."]
        include = ["actuator_kernel_kit*"]
        """
    )


def _render_vllm_plugin_py() -> str:
    return (_TEMPLATES_DIR / "plugin.py").read_text(encoding="utf-8")


def _write_optional_runtime_artifacts(
    kit_root: Path, subdir: str, artifacts: Mapping[str, str]
) -> None:
    target = kit_root / subdir
    target.mkdir(parents=True, exist_ok=True)
    for rel, content in sorted(artifacts.items()):
        posix, err = _validate_relpath(rel)
        if err or posix is None:
            raise ValueError(err or f"invalid {subdir} artifact path: {rel!r}")
        dest = target / posix
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")


def _resolve_mode_specs(
    modes: Sequence[ServingModeSpec] | None,
    *,
    opt_class: str,
    parity_dtype: str,
    op_modules: Sequence[tuple[str, str]],
    all_timed: bool,
    qg_receipt: Mapping[str, Any] | None,
) -> list[ServingModeSpec]:
    if modes:
        specs = []
        for ms in modes:
            if ms.measured and not all_timed:
                raise ValueError(
                    f"mode {ms.name!r} sets measured=True without verified CUDA timing receipts"
                )
            specs.append(
                ServingModeSpec(
                    ms.name,
                    ms.runtime,
                    ms.optimization_class,
                    _normalize_vllm_flags(ms.vllm_flags),
                    {"VLLM_PLUGINS": "actuator_kernel_kit", **ms.env},
                    bool(ms.measured and all_timed),
                    ms.measured_shapes,
                    ms.speedup_vs_stock,
                )
            )
    else:
        name = (
            "parity_preserving_default"
            if opt_class == OPTIMIZATION_CLASS_PARITY_PRESERVING
            else "bounded_loss_verified"
        )
        specs = [
            ServingModeSpec(
                name,
                "vllm",
                opt_class,
                ("--dtype", normalize_vllm_dtype(parity_dtype), "--enforce-eager"),
                {"VLLM_PLUGINS": "actuator_kernel_kit"},
                all_timed,
                tuple(op for op, _ in op_modules) if all_timed else (),
            )
        ]
    for ms in specs:
        if ms.optimization_class not in _ALLOWED_OPT_CLASSES:
            raise ValueError(
                f"mode {ms.name!r} has invalid optimization_class {ms.optimization_class!r}"
            )
        if ms.optimization_class == OPTIMIZATION_CLASS_BOUNDED_LOSS and not (
            qg_receipt and qg_receipt.get("passed")
        ):
            raise ValueError(
                f"mode {ms.name!r} declares bounded_loss without passing quality_gate_receipt"
            )
    return specs


_BUILD_KIT_OPTS = frozenset(
    {"quality_gate_receipt", "modes", "roofline", "sglang_artifacts", "llamacpp_artifacts"}
)


def build_serving_kit(
    destination: str | Path,
    *,
    model_id: str,
    gpu_arch: str,
    kernels: Mapping[str, str],
    verification_receipts: Sequence[Mapping[str, Any]],
    parity: ParityDeclaration,
    optimization_class: str = OPTIMIZATION_CLASS_PARITY_PRESERVING,
    **options: Any,
) -> Path:
    """Build a SHA-256 sealed ``serving-kit/`` directory under ``destination``."""
    bad = sorted(set(options) - _BUILD_KIT_OPTS)
    if bad:
        raise TypeError(f"build_serving_kit() got unexpected keyword argument(s): {', '.join(bad)}")
    quality_gate_receipt = options.get("quality_gate_receipt")
    modes = options.get("modes")
    roofline = options.get("roofline")
    sglang_artifacts = options.get("sglang_artifacts")
    llamacpp_artifacts = options.get("llamacpp_artifacts")
    if not kernels:
        raise ValueError("build_serving_kit requires at least one verified kernel")
    if optimization_class not in _ALLOWED_OPT_CLASSES:
        raise ValueError(f"invalid optimization_class {optimization_class!r}")
    errs = parity.validate()
    if errs:
        raise ValueError(f"invalid parity declaration: {'; '.join(errs)}")
    if optimization_class == OPTIMIZATION_CLASS_BOUNDED_LOSS and not (
        quality_gate_receipt and quality_gate_receipt.get("passed")
    ):
        raise ValueError("bounded_loss requires an explicit quality_gate_receipt with passed=True")

    by_sha = _index_verified_receipts_by_sha(verification_receipts)
    matched = {}
    sha_map = {}
    for op_name, src in sorted(kernels.items()):
        safe = "".join(c if (c.isalnum() or c == "_") else "_" for c in op_name.strip())
        if not safe:
            raise ValueError(f"invalid kernel op name: {op_name!r}")
        sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
        rec = by_sha.get(sha)
        if rec is None:
            raise ValueError(
                (
                    f"kernel {op_name!r} (sha256={sha[:16]}...) has no matching passing "
                    "verification receipt"
                )
            )
        rec_op = str(rec.get("op_family") or "").strip()
        if rec_op and rec_op not in {
            op_name.strip(),
            safe,
        }:
            raise ValueError(
                f"kernel {op_name!r} matched receipt for different op_family {rec_op!r}"
            )
        matched[safe], sha_map[safe] = rec, sha

    kit_root = Path(destination).expanduser() / "serving-kit"
    if kit_root.exists() or kit_root.is_symlink():
        raise FileExistsError(f"serving-kit destination already exists: {kit_root}")
    k_dir = kit_root / "kernels"
    v_dir = kit_root / "vllm"
    vp_dir = kit_root / "vllm" / "actuator_kernel_kit"
    k_dir.mkdir(parents=True, exist_ok=True)
    vp_dir.mkdir(parents=True, exist_ok=True)

    op_mods = []
    op_sigs = {}
    for op_name, src in sorted(kernels.items()):
        safe = "".join(c if (c.isalnum() or c == "_") else "_" for c in op_name.strip())
        (k_dir / f"{safe}.py").write_text(src, encoding="utf-8")
        op_mods.append((safe, f"{safe}.py"))
        op_sigs[safe] = _infer_op_signature(safe, src)

    (k_dir / "__init__.py").write_text("", encoding="utf-8")
    (k_dir / "registry.py").write_text(
        _render_kernel_registry_py(op_mods, op_sigs), encoding="utf-8"
    )
    (v_dir / "pyproject.toml").write_text(_render_vllm_pyproject_toml(), encoding="utf-8")
    (vp_dir / "__init__.py").write_text(
        '"""Actuator verified custom GPU kernel plugin for vLLM."""\n', encoding="utf-8"
    )
    (vp_dir / "plugin.py").write_text(_render_vllm_plugin_py(), encoding="utf-8")
    (v_dir / "launch.py").write_text(
        (_TEMPLATES_DIR / "launch.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (kit_root / "verify_serving.py").write_text(
        (_TEMPLATES_DIR / "verify_serving.py").read_text(encoding="utf-8"), encoding="utf-8"
    )

    targets = ["vllm"]
    for sub, arts in (("sglang", sglang_artifacts), ("llamacpp", llamacpp_artifacts)):
        if arts:
            _write_optional_runtime_artifacts(kit_root, sub, arts)
            targets.append(sub)

    mode_specs = _resolve_mode_specs(
        modes,
        opt_class=optimization_class,
        parity_dtype=parity.dtype,
        op_modules=op_mods,
        all_timed=all(_receipt_has_verified_timing(r) for r in matched.values()),
        qg_receipt=quality_gate_receipt,
    )
    (kit_root / "modes.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "default_mode": mode_specs[0].name,
                "modes": [m.as_dict() for m in mode_specs],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (kit_root / "receipt.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "created_at": datetime.now(UTC).isoformat(),
                "model_id": model_id,
                "gpu_arch": gpu_arch,
                "optimization_class": optimization_class,
                "parity": parity.as_dict(),
                "targets": targets,
                "kernel_sha256_by_op": sha_map,
                "roofline": dict(roofline) if roofline else None,
                "quality_gate_receipt": dict(quality_gate_receipt)
                if quality_gate_receipt
                else None,
                "verification_receipts": [dict(r) for r in verification_receipts],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    entries = {}
    tree_h = hashlib.sha256()
    for p in sorted(x for x in kit_root.rglob("*") if x.is_file()):
        if "__pycache__" in p.relative_to(kit_root).parts or p.name.endswith((".pyc", ".pyo")):
            continue
        rel = p.relative_to(kit_root).as_posix()
        if rel == "manifest.json":
            continue
        sha = _sha256_file(p)
        sz = p.stat().st_size
        entries[rel] = {"sha256": sha, "bytes": sz}
        tree_h.update(f"{rel}:{sha}:{sz}\n".encode("utf-8"))
    (kit_root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "artifact_kind": "kernel_kit",
                "model_id": model_id,
                "gpu_arch": gpu_arch,
                "optimization_class": optimization_class,
                "parity": parity.as_dict(),
                "targets": targets,
                "kit_sha256": tree_h.hexdigest(),
                "files": entries,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return kit_root


def _verify_entries(
    root: Path, res_root: Path, files: Mapping[str, Any]
) -> tuple[set[str], dict[str, str], str, list[str]]:
    valid = set()
    shas = {}
    probs = []
    tree_h = hashlib.sha256()
    for rel, meta in sorted(files.items()):
        posix, err = _validate_relpath(rel)
        if err or posix is None:
            probs.append(err or f"Invalid path {rel!r}")
            continue
        cur = root
        c_err = None
        st = None
        for part in posix.parts:
            cur = cur / part
            try:
                st = os.lstat(cur)
            except OSError:
                c_err = f"Missing serving-kit file: {rel}"
                break
            if stat.S_ISLNK(st.st_mode):
                c_err = f"Symlink not allowed in serving-kit path: {rel}"
                break
        if c_err or st is None or not stat.S_ISREG(st.st_mode):
            probs.append(c_err or f"Serving-kit entry is not a regular file: {rel}")
            continue
        target = root / posix
        if not target.resolve(strict=True).is_relative_to(res_root):
            probs.append(f"Serving-kit file escapes root: {rel}")
            continue
        valid.add(rel)
        actual = _sha256_file(target)
        shas[rel] = actual
        if isinstance(meta, Mapping) and actual != meta.get("sha256"):
            probs.append(f"SHA256 mismatch for {rel}")
        if (
            isinstance(meta, Mapping)
            and isinstance(meta.get("bytes"), int)
            and st.st_size != meta["bytes"]
        ):
            probs.append(f"Size mismatch for {rel}")
        tree_h.update(f"{rel}:{actual}:{st.st_size}\n".encode("utf-8"))
    return valid, shas, tree_h.hexdigest(), probs


def verify_serving_kit(kit_dir: str | Path) -> tuple[bool, list[str]]:
    """Verify per-file SHA-256, byte sizes, path confinement, receipt binding, and parity contracts."""
    root = Path(kit_dir).expanduser()
    try:
        rst = os.lstat(root)
    except OSError:
        return False, [f"Missing serving-kit directory: {root}"]
    if stat.S_ISLNK(rst.st_mode) or not stat.S_ISDIR(rst.st_mode):
        return False, [f"serving-kit root must be a regular directory: {root}"]
    mp = root / "manifest.json"
    try:
        mst = os.lstat(mp)
        if stat.S_ISLNK(mst.st_mode) or not stat.S_ISREG(mst.st_mode):
            return False, ["manifest.json must be a regular file"]
        manifest = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"Could not read manifest.json: {exc}"]
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("files"), dict)
        or not manifest["files"]
    ):
        return False, ["manifest.json must contain a non-empty 'files' map"]

    probs: list[str] = []
    opt_cls = str(manifest.get("optimization_class") or "")
    if opt_cls not in _ALLOWED_OPT_CLASSES:
        probs.append(f"Invalid optimization_class in manifest: {opt_cls!r}")
    pr = manifest.get("parity")
    if isinstance(pr, Mapping):
        probs.extend(
            ParityDeclaration(
                str(pr.get("mode") or ""),
                int(pr.get("num_prompts") or 0),
                int(pr.get("matched_prompts") or 0),
                pr.get("atol"),
                pr.get("rtol"),
                pr.get("top1_agreement"),
                str(pr.get("dtype") or "bf16"),
            ).validate()
        )
    else:
        probs.append("manifest.json is missing 'parity' declaration")

    valid, shas, tree_sha, e_probs = _verify_entries(root, root.resolve(), manifest["files"])
    probs.extend(e_probs)
    if manifest.get("kit_sha256") != tree_sha:
        probs.append("kit_sha256 mismatch in manifest.json")

    disk = set()
    pending = [(root, "")]
    while pending:
        folder, pref = pending.pop()
        with os.scandir(folder) as it:
            for e in sorted(it, key=lambda x: x.name):
                rp = f"{pref}{e.name}"
                st = os.lstat(folder / e.name)
                if stat.S_ISLNK(st.st_mode):
                    probs.append(f"Symlink not allowed inside serving-kit: {rp}")
                elif stat.S_ISDIR(st.st_mode) and e.name != "__pycache__":
                    pending.append((folder / e.name, f"{rp}/"))
                elif (
                    stat.S_ISREG(st.st_mode)
                    and not e.name.endswith((".pyc", ".pyo"))
                    and rp != "manifest.json"
                ):
                    disk.add(rp)
                elif not stat.S_ISDIR(st.st_mode) and not stat.S_ISREG(st.st_mode):
                    probs.append(f"Non-regular file inside serving-kit: {rp}")
    probs.extend(f"Extra unmanifested file inside serving-kit: {x}" for x in sorted(disk - valid))

    rp_file = root / "receipt.json"
    if "receipt.json" not in valid or not rp_file.is_file() or rp_file.is_symlink():
        probs.append("Missing required receipt.json regular file in serving-kit")
    else:
        try:
            rec = json.loads(rp_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            probs.append(f"Could not parse receipt.json: {exc}")
            rec = None
        if isinstance(rec, Mapping):
            if opt_cls == OPTIMIZATION_CLASS_BOUNDED_LOSS and not (
                isinstance(rec.get("quality_gate_receipt"), Mapping)
                and rec["quality_gate_receipt"].get("passed")
            ):
                probs.append("bounded_loss serving-kit is missing a passing quality_gate_receipt")
            try:
                by_sha = _index_verified_receipts_by_sha(rec.get("verification_receipts") or [])
            except ValueError as exc:
                probs.append(str(exc))
            else:
                for rel, sha in sorted(shas.items()):
                    if (
                        rel.startswith("kernels/")
                        and rel.endswith(".py")
                        and rel not in {"kernels/__init__.py", "kernels/registry.py"}
                        and sha not in by_sha
                    ):
                        probs.append(
                            (
                                f"Kernel {rel} (sha256={sha[:16]}...) has no matching passing "
                                "verification receipt"
                            )
                        )
        elif rec is not None:
            probs.append("receipt.json must contain a JSON object")
    return (not probs), probs


def preflight_serving_mode(
    kit_dir: str | Path,
    *,
    mode_name: str | None = None,
    model_id: str | None = None,
    extra_flags: Sequence[str] = (),
    target_gpu_arch: str | None = None,
) -> PreflightResult:
    """Validate serving-kit integrity and refuse unmeasured mode/flag combinations."""
    root = Path(kit_dir).expanduser()
    ok, problems = verify_serving_kit(root)
    if not ok:
        return PreflightResult(False, mode_name or "", [], {}, problems)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    modes_doc = json.loads((root / "modes.json").read_text(encoding="utf-8"))
    by_name = {
        str(m["name"]): m
        for m in modes_doc.get("modes", [])
        if isinstance(m, Mapping) and "name" in m
    }
    chosen = mode_name or str(modes_doc.get("default_mode") or "")
    if chosen not in by_name:
        return PreflightResult(
            False,
            chosen,
            [],
            {},
            [f"unknown serving mode {chosen!r}; measured modes are {sorted(by_name)}"],
        )
    mode = by_name[chosen]
    probs: list[str] = []
    if not mode.get("measured"):
        probs.append(f"serving mode {chosen!r} is unmeasured")
    k_arch = str(manifest.get("gpu_arch") or "").strip().lower()
    if target_gpu_arch and k_arch and target_gpu_arch.strip().lower() != k_arch:
        probs.append(
            f"GPU architecture mismatch: kit verified for {k_arch!r}, target is {target_gpu_arch!r}"
        )
    m_flags = list(_normalize_vllm_flags([str(f) for f in (mode.get("vllm_flags") or [])]))
    unmeasured = [str(f) for f in extra_flags if str(f) not in set(m_flags)]
    if unmeasured:
        probs.append(
            f"refusing unmeasured flag combination {unmeasured!r} not declared in mode {chosen!r}"
        )
    from actuator.runtime.vllm_server import build_vllm_serve_cmd

    cmd, _, _ = build_vllm_serve_cmd(
        model_id or str(manifest.get("model_id") or ""),
        entrypoint="vllm_serve",
        extra_args=m_flags,
    )
    env = {
        "VLLM_PLUGINS": "actuator_kernel_kit",
        **{str(k): str(v) for k, v in (mode.get("env") or {}).items()},
        "ACTUATOR_KERNEL_KIT_DIR": str(root.resolve()),
    }
    return PreflightResult(not probs, chosen, cmd, env, probs)
