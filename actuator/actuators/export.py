"""Write a model, GGUF, delivery bundle or kernel kit once: staged, checked, then moved into place."""

from __future__ import annotations

import hashlib
import json
import struct
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import read_json as _read_json_dict


class ExportRefused(RuntimeError):
    """A requested artifact cannot be produced or validated honestly."""


@dataclass(frozen=True)
class ExportArtifact:
    format: str
    path: str
    digest: str | None
    files: tuple[str, ...]
    exporter: str
    metadata: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "files": list(self.files)}


def _files(root: Path) -> dict[str, Path]:
    if root.is_file():
        return {root.name: root}
    if not root.is_dir():
        raise ExportRefused(f"converter produced no artifact at {root}")
    found = {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*")) if p.is_file()}
    if not found:
        raise ExportRefused(f"converter produced an empty artifact directory at {root}")
    return found


def _digest(files: Mapping[str, Path]) -> str:
    whole = hashlib.sha256()
    for name, path in files.items():
        encoded = name.encode("utf-8")
        whole.update(struct.pack("<Q", len(encoded)) + encoded)
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                whole.update(chunk)
    return f"sha256:{whole.hexdigest()}"


def inspect_artifact(path: str | Path, *, format_name: str = "backend-native") -> ExportArtifact:
    root = Path(path).resolve()
    files = _files(root)
    count = {"file_count": len(files)}
    return ExportArtifact(
        format_name, str(root), _digest(files), tuple(files), "existing-artifact", count
    )


def _publish(
    destination: str | Path,
    make: Callable[[Path], Any],
    describe: Callable[[Path], dict[str, Any]],
    *,
    format_name: str,
    exporter: str,
    hashed: bool = True,
) -> ExportArtifact:
    """``make`` the artifact beside ``destination``, ``describe`` (and check) it, then move it."""
    target = Path(destination)
    if target.exists() or target.is_symlink():
        raise ExportRefused(f"export destination {target} already exists; refusing to overwrite")
    beside = next(folder for folder in target.absolute().parents if folder.is_dir())
    with tempfile.TemporaryDirectory(prefix=".actuator-export-", dir=beside) as work:
        staged = Path(work) / target.name
        make(staged)
        files = _files(staged)
        metadata = describe(staged)
        digest = _digest(files) if hashed else None
        if target.exists() or target.is_symlink():
            raise ExportRefused(f"export destination {target} appeared during conversion")
        target.parent.mkdir(parents=True, exist_ok=True)
        staged.rename(target)
    return ExportArtifact(format_name, str(target), digest, tuple(files), exporter, metadata)


def export_backend_native(
    source: Any,
    destination: str | Path,
    *,
    exporter: Callable[[Any, Path], Any],
    hashed: bool = True,
) -> ExportArtifact:
    return _publish(
        destination,
        lambda staged: exporter(source, staged),
        lambda s: {
            "artifact_kind": "file" if s.is_file() else "directory",
            "file_count": len(_files(s)),
        },
        format_name="backend-native",
        exporter=f"{exporter.__module__}.{exporter.__qualname__}",
        hashed=hashed,
    )


def _gguf_facts(path: Path) -> tuple[Any, dict[str, Any]]:
    from actuator.compress._gguf_io import read_gguf_header

    if not path.is_file():
        raise ExportRefused(f"GGUF converter produced no file at {path}")
    try:
        header = read_gguf_header(path)
    except (ActuatorRefusal, EOFError, ValueError, OSError) as exc:
        raise ExportRefused(f"invalid GGUF header: {exc}") from exc
    if header.version not in (2, 3) or not header.tensor_count:
        raise ExportRefused(
            f"GGUF invalid version ({header.version}) or tensor_count ({header.tensor_count})"
        )
    return header, {
        "artifact_kind": "file",
        "gguf_version": header.version,
        "tensor_count": header.tensor_count,
        "metadata_kv_count": len(header.kv_map),
    }


def export_gguf(
    destination: str | Path,
    make: Callable[[Path], Any],
    *,
    tensor_types: Mapping[str, str],
    exporter: str,
) -> ExportArtifact:
    return _publish(
        destination,
        make,
        lambda staged: {**_gguf_facts(staged)[1], "tensor_types": dict(tensor_types)},
        format_name="gguf",
        exporter=exporter,
    )


def export_lora_gguf(
    source: str | Path,
    destination: str | Path,
    *,
    base_gguf: str | Path | None = None,
    lora_dtype: str = "q8_0",
    architecture: str | None = None,
) -> ExportArtifact:
    from actuator.compress._gguf_io import kv_get
    from actuator.compress.lora_gguf import export_peft_to_lora_gguf

    if Path(destination).suffix.lower() != ".gguf":
        raise ExportRefused("GGUF LoRA destination must end in .gguf")

    def describe(staged: Path) -> dict[str, Any]:
        hdr, facts = _gguf_facts(staged)
        return {
            **facts,
            "architecture": kv_get(hdr, "general.architecture"),
            "general_type": kv_get(hdr, "general.type"),
            "adapter_type": kv_get(hdr, "adapter.type"),
            "lora_alpha": float(kv_get(hdr, "adapter.lora.alpha")),
            "lora_dtype": lora_dtype.strip().lower(),
        }

    return _publish(
        destination,
        lambda staged: export_peft_to_lora_gguf(
            source, staged, base_gguf=base_gguf, lora_dtype=lora_dtype, architecture=architecture
        ),
        describe,
        format_name="lora-gguf",
        exporter="actuator.compress.lora_gguf.export_peft_to_lora_gguf",
    )


def export_checkpoint(
    source: Path,
    destination: str | Path,
    *,
    converter: Callable[[Path, Path], Any],
    format_name: str,
    exporter: str | None = None,
    quantized: bool = False,
) -> ExportArtifact:
    """A Hugging Face style folder that ``converter(source, path)`` writes, checked to load."""
    from actuator.io.checkpoints import read_safetensors_header

    def describe(staged: Path) -> dict[str, Any]:
        config = _read_json_dict(staged / "config.json")
        if config is None:
            raise ExportRefused(f"{format_name} output has no readable config.json")
        kind = config.get("model_type")
        if not isinstance(kind, str) or not kind:
            raise ExportRefused(f"{format_name} config.json missing model_type")
        if quantized and not config.get("quantization_config"):
            raise ExportRefused(f"{format_name} output missing quantization_config")
        weights = sorted(staged.glob("model*.safetensors"))
        if not weights:
            raise ExportRefused(f"{format_name} output has no model*.safetensors")
        for file in weights:
            try:
                tensors = read_safetensors_header(file).tensors
            except ActuatorRefusal as exc:
                raise ExportRefused(str(exc)) from exc
            if not tensors:
                raise ExportRefused(f"{file.name} declares no tensors")
        names = [f.name for f in weights]
        return {"artifact_kind": "directory", "model_type": kind, "weight_files": names}

    return _publish(
        destination,
        lambda staged: converter(source, staged),
        describe,
        format_name=format_name,
        exporter=exporter or f"{converter.__module__}.{converter.__qualname__}",
    )


def _record(kind: type, raw: Any, **defaults: Any) -> Any:
    """``raw`` as the dataclass ``kind``: itself, or a mapping with what it lacks filled in."""
    from pydantic import TypeAdapter, ValidationError

    if raw is None or isinstance(raw, kind):
        return raw
    if not isinstance(raw, Mapping):
        raise ExportRefused(f"unsupported {kind.__name__} type {type(raw).__name__}")
    names = {spec.name for spec in fields(kind)}
    given = {k: v for k, v in raw.items() if k in names and v is not None}
    try:
        return TypeAdapter(kind).validate_python({**defaults, **given})
    except ValidationError as exc:
        reasons = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise ExportRefused(f"invalid {kind.__name__}: {reasons}") from exc


def _harness_patch(raw: Any) -> Any:
    from actuator.harness.contracts import HarnessPatchArtifact

    if isinstance(raw, (str, Path)):
        folder = Path(raw).expanduser()
        if not folder.is_dir():
            raise ExportRefused(f"harness patch directory missing: {folder}")
        own = ("patch_metadata.json", "patch.diff")
        meta = _read_json_dict(folder / own[0]) or {}
        if (folder / own[1]).is_file():
            meta["diff_text"] = (folder / own[1]).read_text(encoding="utf-8")
        changed = tuple(n for n, p in _files(folder).items() if p.name not in own)
        raw = {"patch_id": folder.name, "changed_files": changed, **meta, "patch_dir": folder}
    return _record(
        HarnessPatchArtifact,
        raw,
        patch_id="patch",
        engine="gepa",
        base_surface_sha256="",
        patch_dir=Path("."),
        changed_files=(),
        diff_text="",
        escaped_violations=0,
        promoted=True,
        **{f"{s}_{w}": 0.0 for s in ("dev_score", "guard_block_rate") for w in ("before", "after")},
    )


def _harness_verdict(raw: Any) -> Any:
    from actuator.harness.contracts import HarnessVerdictReport

    if isinstance(raw, (str, Path)):
        path = Path(raw).expanduser()
        raw = _read_json_dict(path)
        if raw is None:
            raise ExportRefused(f"verdict JSON missing: {path}")
    if isinstance(raw, Mapping):
        tasks = raw.get("n_test") or raw.get("unique_task_ids") or 0
        sanity = raw.get("sanity") or raw.get("harness_sanity") or {}
        raw = {"n_test": tasks, "unique_task_ids": tasks, **raw, "sanity": sanity}
    floats = ("base_avg_at_k", "candidate_avg_at_k", "delta_avg_at_k", "ci_95_low", "ci_95_high")
    return _record(
        HarnessVerdictReport,
        raw,
        primary_metric="avg@k",
        k_attempts=1,
        infra_errors=0,
        p_value=None,
        verdict="indeterminate",
        **dict.fromkeys(floats, 0.0),
    )


def _publish_kit(
    destination: str | Path,
    subdir: str,
    build: Callable[..., Any],
    parts: Mapping[str, Any],
    verify: Callable[[Path], tuple[bool, list[str]]],
    *,
    manifest: str,
    sealed: Sequence[str],
    format_name: str,
) -> ExportArtifact:
    root = Path(destination).expanduser()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ExportRefused(f"export destination {root} already exists; refusing to overwrite")

    def make(staged: Path) -> None:
        try:
            build(staged.parent, **parts)
        except (OSError, ValueError) as exc:
            raise ExportRefused(f"failed to assemble {format_name}: {exc}") from exc

    def describe(staged: Path) -> dict[str, Any]:
        ok, problems = verify(staged)
        if not ok:
            raise ExportRefused(f"{format_name} failed verification: {'; '.join(problems)}")
        written = json.loads((staged / manifest).read_text(encoding="utf-8"))
        return {**{k: written.get(k) for k in sealed}, "file_count": len(_files(staged))}

    return _publish(
        root / subdir,
        make,
        describe,
        format_name=format_name,
        exporter=f"{build.__module__}.{build.__qualname__}",
    )


def export_harness_bundle(
    destination: str | Path,
    *,
    adapter_dir: str | Path | None = None,
    harness_patch: Any = None,
    verifiers_manifest: Mapping[str, Any] | None = None,
    verdict: Any = None,
    receipt_path: str | Path | None = None,
    acl_scope: str = "org",
    format_name: str = "bundle",
) -> ExportArtifact:
    from actuator.eval.harness_verdict import verify_harness_bundle, write_harness_bundle

    if adapter_dir is None and harness_patch is None:
        raise ExportRefused(f"{format_name} export needs an adapter_dir or a harness_patch")
    parts = {
        "adapter_dir": Path(adapter_dir).expanduser() if adapter_dir else None,
        "harness_patch": _harness_patch(harness_patch),
        "verifiers_manifest": dict(verifiers_manifest or {}),
        "verdict": _harness_verdict(verdict),
        "receipt_path": Path(receipt_path).expanduser() if receipt_path else None,
        "acl_scope": acl_scope,
    }
    held = [f"has_{p}" for p in ("adapter", "harness_patch", "verdict", "receipt")]
    return _publish_kit(
        destination,
        "bundle",
        write_harness_bundle,
        parts,
        verify_harness_bundle,
        manifest="bundle_manifest.json",
        sealed=("artifact_kind", "acl_scope", "bundle_sha256", *held),
        format_name=format_name,
    )


def export_kernel_kit(
    destination: str | Path,
    *,
    kernels: Mapping[str, str],
    verification_receipts: Sequence[Mapping[str, Any]],
    parity: Any,
    optimization_class: str = "parity_preserving",
    modes: Sequence[Any] | None = None,
    **options: Any,
) -> ExportArtifact:
    from actuator.kernels.serving_kit import (
        ParityDeclaration,
        ServingModeSpec,
        build_serving_kit,
        verify_serving_kit,
    )

    parts = {
        **options,
        "kernels": kernels,
        "verification_receipts": verification_receipts,
        "parity": ParityDeclaration.from_mapping(parity) if isinstance(parity, Mapping) else parity,
        "optimization_class": optimization_class,
        "modes": [
            _record(ServingModeSpec, m, name="default", optimization_class=optimization_class)
            for m in modes or ()
        ],
    }
    model = ("model_id", "gpu_arch", "optimization_class", "parity", "targets")
    return _publish_kit(
        destination,
        "serving-kit",
        build_serving_kit,
        parts,
        verify_serving_kit,
        manifest="manifest.json",
        sealed=("artifact_kind", *model, "kit_sha256"),
        format_name="kernel-kit",
    )
