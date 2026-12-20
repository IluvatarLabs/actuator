"""Fail-closed adapter surfaces for external model export formats.

Exports are backend-native, GGUF, and MLX artifacts.  Actuator does
not own those file-format implementations: the model backend owns its native
``save_pretrained`` surface, llama.cpp owns the GGUF conversion path (its converter
and ``llama-quantize``, which ``actuator export`` runs), ``mlx-lm`` owns MLX
conversion, and torchao and llm-compressor own their quantized checkpoints
(:mod:`actuator.actuators.quantize` runs each).  Reimplementing any of them here would
create a plausible-looking but untrustworthy model.

This module owns the smaller boundary that *is* ours:

* invoke a real backend or caller-supplied converter against a staging path;
* refuse when the required conversion capability was not supplied;
* validate the resulting container's identifying structure;
* hash every emitted file and record the converter identity; and
* publish only after validation, without overwriting an existing destination.

The checks prove that the emitted bytes have the format's required identifying
structure.  They do not prove full semantic loadability or inference parity;
those remain evaluations against a real loader and runtime, outside this offline
adapter seam.
"""

from __future__ import annotations

import hashlib
import json
import struct
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "ExportArtifact",
    "ExportRefused",
    "export_backend_native",
    "export_checkpoint",
    "export_gguf",
    "export_harness_bundle",
    "export_harness_patch",
    "export_kernel_kit",
    "export_lora_gguf",
    "export_mlx",
    "export_tokenizer_kit",
    "inspect_artifact",
]


class ExportRefused(RuntimeError):
    """A requested artifact cannot be produced or validated honestly."""


@dataclass(frozen=True)
class ExportArtifact:
    """A published export, with byte identity and conversion provenance. ``digest`` is
    ``None`` only for one published with ``hashed=False``, until its reader's own read of the
    bytes gives it (:func:`export_backend_native`)."""

    format: str
    path: str
    digest: str | None
    files: tuple[str, ...]
    exporter: str
    metadata: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "path": self.path,
            "digest": self.digest,
            "files": list(self.files),
            "exporter": self.exporter,
            "metadata": dict(self.metadata),
        }


def _callable_name(function: Callable[..., Any]) -> str:
    module = getattr(function, "__module__", None) or type(function).__module__
    name = getattr(function, "__qualname__", None) or type(function).__qualname__
    return f"{module}.{name}"


def _artifact_files(path: Path) -> tuple[Path, ...]:
    if path.is_file():
        return (path,)
    if not path.is_dir():
        raise ExportRefused(f"the converter produced no artifact at {path}")
    files = tuple(sorted(item for item in path.rglob("*") if item.is_file()))
    if not files:
        raise ExportRefused(f"the converter produced an empty artifact directory at {path}")
    return files


def _relative_names(root: Path, files: tuple[Path, ...]) -> tuple[str, ...]:
    if root.is_file():
        return (root.name,)
    return tuple(path.relative_to(root).as_posix() for path in files)


def _digest(root: Path, files: tuple[Path, ...]) -> str:
    """Hash names and bytes so a directory layout is part of its identity."""
    digest = hashlib.sha256()
    for name, path in zip(_relative_names(root, files), files, strict=True):
        encoded = name.encode("utf-8")
        digest.update(struct.pack("<Q", len(encoded)))
        digest.update(encoded)
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def inspect_artifact(path: str | Path, *, format_name: str = "backend-native") -> ExportArtifact:
    """Identify existing bytes with the exporter's identical name-and-byte hash.

    This is identity, not loadability. The runtime evaluator owns actual loading.
    """
    root = Path(path).resolve()
    files = _artifact_files(root)
    return ExportArtifact(
        format_name,
        str(root),
        _digest(root, files),
        _relative_names(root, files),
        "existing-artifact",
        {"file_count": len(files)},
    )


def _publish(
    destination: str | Path,
    *,
    format_name: str,
    exporter_name: str,
    invoke: Callable[[Path], None],
    validate: Callable[[Path], dict[str, Any]],
    hashed: bool = True,
) -> ExportArtifact:
    target = Path(destination)
    if target.exists() or target.is_symlink():
        raise ExportRefused(
            f"export destination {target} already exists; Actuator will not overwrite it"
        )
    target.parent.mkdir(parents=True, exist_ok=True)

    # The target itself does not exist inside this temporary parent.  Converters
    # may therefore implement either file or directory outputs in their native
    # way, and a failure is deleted with the staging parent rather than leaving a
    # deployable-looking partial artifact at the requested path.
    with tempfile.TemporaryDirectory(prefix=".actuator-export-", dir=target.parent) as work:
        staged = Path(work) / target.name
        invoke(staged)
        metadata = validate(staged)
        files = _artifact_files(staged)
        names = _relative_names(staged, files)
        digest = _digest(staged, files) if hashed else None
        if target.exists() or target.is_symlink():
            raise ExportRefused(
                f"export destination {target} appeared during conversion; refusing to overwrite it"
            )
        staged.rename(target)

    return ExportArtifact(
        format=format_name,
        path=str(target),
        digest=digest,
        files=names,
        exporter=exporter_name,
        metadata=metadata,
    )


def export_backend_native(
    source: Any,
    destination: str | Path,
    *,
    exporter: Callable[[Any, Path], None] | None = None,
    hashed: bool = True,
) -> ExportArtifact:
    """Publish the backend's own checkpoint representation.

    With no explicit ``exporter``, ``source.save_pretrained`` is the capability
    boundary.  An arbitrary object is never serialized as a substitute.

    ``hashed=False`` publishes without reading the bytes back to hash them (``digest``
    ``None``), for an export whose next reader reads them whole anyway and takes their identity
    in that read, with this module's own hash (:func:`inspect_artifact`): the final measurement
    (``flows._final_measurement``), whose load then finds them in memory, one read of the
    weights where there were two.
    """
    if exporter is None:
        save_pretrained = getattr(source, "save_pretrained", None)
        if not callable(save_pretrained):
            raise ExportRefused(
                "backend-native export requires either a callable exporter or a source "
                "with a real save_pretrained method"
            )
        exporter_name = _callable_name(save_pretrained)

        def invoke(path: Path) -> None:
            save_pretrained(path)

    else:
        if not callable(exporter):
            raise ExportRefused("backend-native exporter must be callable")
        exporter_name = _callable_name(exporter)

        def invoke(path: Path) -> None:
            exporter(source, path)

    def validate(path: Path) -> dict[str, Any]:
        files = _artifact_files(path)
        return {
            "artifact_kind": "file" if path.is_file() else "directory",
            "file_count": len(files),
        }

    return _publish(
        destination,
        format_name="backend-native",
        exporter_name=exporter_name,
        invoke=invoke,
        validate=validate,
        hashed=hashed,
    )


def _validate_tensor_types(tensor_types: Mapping[str, str]) -> dict[str, str]:
    declared = dict(tensor_types)
    if not declared:
        raise ExportRefused(
            "GGUF export requires a non-empty tensor_types mapping so the converter's "
            "per-tensor typing request is explicit"
        )
    if any(not isinstance(name, str) or not name for name in declared):
        raise ExportRefused("GGUF tensor_types keys must be non-empty tensor names")
    if any(not isinstance(kind, str) or not kind for kind in declared.values()):
        raise ExportRefused("GGUF tensor_types values must be non-empty GGUF type names")
    return declared


def export_gguf(
    source: Any,
    destination: str | Path,
    *,
    converter: Callable[..., None] | None = None,
    tensor_types: Mapping[str, str],
    converter_name: str | None = None,
) -> ExportArtifact:
    """Invoke a real GGUF converter with an explicit per-tensor typing request.

    The converter is injected rather than imported or guessed here: ``actuator
    export`` binds llama.cpp's converter, and ``llama-quantize`` after it for a
    quantized type such as ``{"*": "q4_k_m"}``, without this seam downloading a
    model, selecting hardware, or silently changing quantization policy.

    ``converter_name`` is recorded as the exporter when given: the converter a
    wrapping callable runs (the CLI's ``--converter``), not the wrapper's own name.
    """
    if converter is None:
        raise ExportRefused(
            "GGUF export requires a caller-supplied real converter (llama.cpp's); no "
            "converter was provided"
        )
    if not callable(converter):
        raise ExportRefused("GGUF converter must be callable")
    target = Path(destination)
    if target.suffix.lower() != ".gguf":
        raise ExportRefused("GGUF export destination must end in .gguf")
    declared = _validate_tensor_types(tensor_types)

    def invoke(path: Path) -> None:
        converter(source, path, tensor_types=dict(declared))

    def validate(path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise ExportRefused(f"the GGUF converter produced no file at {path}")
        with path.open("rb") as stream:
            header = stream.read(24)
        if len(header) < 24 or header[:4] != b"GGUF":
            raise ExportRefused("converter output does not have the GGUF magic/header")
        version, tensor_count, metadata_count = struct.unpack("<IQQ", header[4:24])
        if version not in (2, 3):
            raise ExportRefused(f"converter output declares unsupported GGUF version {version}")
        if tensor_count < 1:
            raise ExportRefused("converter output declares a GGUF artifact with no tensors")
        return {
            "artifact_kind": "file",
            "gguf_version": version,
            "tensor_count": tensor_count,
            "metadata_kv_count": metadata_count,
            "tensor_types": dict(declared),
        }

    return _publish(
        target,
        format_name="gguf",
        exporter_name=converter_name or _callable_name(converter),
        invoke=invoke,
        validate=validate,
    )


def export_lora_gguf(
    source: str | Path,
    destination: str | Path,
    *,
    manifest: Any = None,
    base_gguf: str | Path | None = None,
    lora_dtype: str = "q8_0",
    converter: Callable[..., Any] | None = None,
    converter_name: str | None = None,
) -> ExportArtifact:
    """Export a PEFT LoRA adapter directly to a validated ``llama.cpp --lora`` GGUF file.

    Uses :func:`actuator.compress.lora_gguf.export_peft_to_lora_gguf` by default (zero 16-bit
    base model, zero ``llama.cpp`` git clone) and verifies GGUF magic, v2/v3 header,
    ``tensor_count >= 1``, ``general.type == "adapter"``, and ``adapter.type == "lora"`` before
    publishing atomically.
    """
    from actuator.compress._gguf_io import kv_get, read_gguf_header
    from actuator.compress.lora_gguf import export_peft_to_lora_gguf
    from actuator.errors import ActuatorRefusal

    target = Path(destination)
    if target.suffix.lower() != ".gguf":
        raise ExportRefused("GGUF LoRA export destination must end in .gguf")
    if converter is not None and not callable(converter):
        raise ExportRefused("GGUF LoRA converter must be callable")

    active_converter = converter or export_peft_to_lora_gguf
    resolved_exporter = converter_name or _callable_name(active_converter)

    def invoke(path: Path) -> None:
        if converter is not None:
            converter(source, path, lora_dtype=lora_dtype)
        else:
            export_peft_to_lora_gguf(
                source,
                path,
                manifest=manifest,
                base_gguf=base_gguf,
                lora_dtype=lora_dtype,
            )

    def validate(path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise ExportRefused(f"the GGUF LoRA converter produced no file at {path}")
        try:
            header = read_gguf_header(path)
        except (ActuatorRefusal, EOFError, ValueError, OSError) as exc:
            raise ExportRefused(f"GGUF LoRA output failed header validation: {exc}") from exc
        if header.version not in (2, 3):
            raise ExportRefused(
                f"GGUF LoRA output declares unsupported GGUF version {header.version}"
            )
        if header.tensor_count < 1:
            raise ExportRefused("GGUF LoRA output declares no tensors")
        general_type = kv_get(header, "general.type")
        if general_type != "adapter":
            raise ExportRefused(
                f"GGUF LoRA output must declare general.type='adapter', got {general_type!r}"
            )
        adapter_type = kv_get(header, "adapter.type")
        if adapter_type != "lora":
            raise ExportRefused(
                f"GGUF LoRA output must declare adapter.type='lora', got {adapter_type!r}"
            )
        arch = kv_get(header, "general.architecture")
        if not isinstance(arch, str) or not arch.strip():
            raise ExportRefused("GGUF LoRA output is missing non-empty general.architecture")
        alpha = kv_get(header, "adapter.lora.alpha")
        return {
            "artifact_kind": "file",
            "gguf_version": header.version,
            "tensor_count": header.tensor_count,
            "metadata_kv_count": header.kv_count,
            "architecture": arch,
            "general_type": general_type,
            "adapter_type": adapter_type,
            "lora_alpha": float(alpha) if alpha is not None else None,
            "lora_dtype": str(lora_dtype).strip().lower(),
        }

    return _publish(
        target,
        format_name="lora-gguf",
        exporter_name=resolved_exporter,
        invoke=invoke,
        validate=validate,
    )


def _validate_safetensors(path: Path) -> None:
    """Check the safetensors framing and that it declares at least one tensor."""
    size = path.stat().st_size
    if size < 9:
        raise ExportRefused(f"weight file {path.name} is not a safetensors container")
    with path.open("rb") as stream:
        header_size_raw = stream.read(8)
        header_size = struct.unpack("<Q", header_size_raw)[0]
        if header_size < 2 or header_size > size - 8:
            raise ExportRefused(f"weight file {path.name} has an invalid safetensors header")
        header_raw = stream.read(header_size)
    try:
        header = json.loads(header_raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExportRefused(
            f"weight file {path.name} has an invalid safetensors JSON header"
        ) from exc
    if not isinstance(header, dict):
        raise ExportRefused(f"weight file {path.name} has a non-object header")
    tensors = {name: value for name, value in header.items() if name != "__metadata__"}
    if not tensors:
        raise ExportRefused(f"weight file {path.name} declares no tensors")
    payload_size = size - 8 - header_size
    for name, record in tensors.items():
        if not isinstance(record, dict):
            raise ExportRefused(f"tensor {name!r} has an invalid safetensors record")
        offsets = record.get("data_offsets")
        shape = record.get("shape")
        dtype = record.get("dtype")
        if (
            not isinstance(dtype, str)
            or not isinstance(shape, list)
            or not all(isinstance(item, int) and item >= 0 for item in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(item, int) for item in offsets)
            or not 0 <= offsets[0] <= offsets[1] <= payload_size
        ):
            raise ExportRefused(f"tensor {name!r} has invalid safetensors metadata")


def export_checkpoint(
    source: Any,
    destination: str | Path,
    *,
    converter: Callable[[Any, Path], None],
    format_name: str,
    exporter_name: str | None = None,
    quantized: bool = False,
) -> ExportArtifact:
    """Invoke a real converter that writes a Hugging Face-shaped checkpoint directory (MLX,
    torchao, llm-compressor's compressed-tensors) and publish it once its shape checks:
    a ``config.json`` naming its ``model_type`` and ``model*.safetensors`` weights with valid
    framing, which is what every one of those writers saves. ``quantized``: the converter was
    asked to quantize, so ``config.json`` must also declare the ``quantization_config`` each of
    them records (transformers' ``TorchAoConfig``, compressed-tensors, mlx-lm's
    ``utils.py:1085``); a full-precision checkpoint published under a quantized name is the
    plausible-looking wrong artifact this seam exists to refuse."""
    if not callable(converter):
        raise ExportRefused(f"{format_name} converter must be callable")

    def invoke(path: Path) -> None:
        converter(source, path)

    def validate(path: Path) -> dict[str, Any]:
        if not path.is_dir():
            raise ExportRefused(f"the {format_name} converter produced no directory at {path}")
        config_path = path / "config.json"
        if not config_path.is_file():
            raise ExportRefused(f"{format_name} converter output is missing config.json")
        try:
            config = json.loads(config_path.read_text())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExportRefused(f"{format_name} converter output has invalid config.json") from exc
        model_type = config.get("model_type") if isinstance(config, dict) else None
        if not isinstance(model_type, str) or not model_type:
            raise ExportRefused(f"{format_name} config.json must declare a non-empty model_type")
        if quantized and not config.get("quantization_config"):
            raise ExportRefused(
                f"{format_name} converter output is not quantized: its config.json declares "
                f"no quantization_config"
            )
        weights = tuple(sorted(path.glob("model*.safetensors")))
        if not weights:
            raise ExportRefused(
                f"{format_name} converter output contains no model*.safetensors weights"
            )
        for weight in weights:
            _validate_safetensors(weight)
        return {
            "artifact_kind": "directory",
            "model_type": model_type,
            "weight_files": [weight.name for weight in weights],
        }

    return _publish(
        destination,
        format_name=format_name,
        exporter_name=exporter_name or _callable_name(converter),
        invoke=invoke,
        validate=validate,
    )


def export_mlx(
    source: Any,
    destination: str | Path,
    *,
    converter: Callable[[Any, Path], None] | None = None,
    quantized: bool = False,
) -> ExportArtifact:
    """Invoke a real MLX converter and publish a loadable MLX-LM directory shape."""
    if converter is None:
        raise ExportRefused(
            "MLX export requires a caller-supplied real mlx-lm converter; no converter was provided"
        )
    return export_checkpoint(
        source, destination, converter=converter, format_name="mlx", quantized=quantized
    )


def _coerce_harness_patch(raw: Any) -> Any:
    """Coerce a ``HarnessPatchArtifact``, mapping, or patch directory into ``HarnessPatchArtifact``."""
    from actuator.harness.contracts import HarnessPatchArtifact

    if raw is None:
        return None
    if isinstance(raw, HarnessPatchArtifact):
        return raw
    if isinstance(raw, (str, Path)):
        patch_dir = Path(raw).expanduser()
        if not patch_dir.is_dir():
            raise ExportRefused(f"harness patch directory does not exist: {patch_dir}")
        meta_path = patch_dir / "patch_metadata.json"
        diff_path = patch_dir / "patch.diff"
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ExportRefused(f"could not read {meta_path}: {exc}") from exc
            if isinstance(loaded, dict):
                meta = loaded
        diff_text = (
            diff_path.read_text(encoding="utf-8")
            if diff_path.is_file()
            else str(meta.get("diff_text") or "")
        )
        changed = meta.get("changed_files")
        if isinstance(changed, (list, tuple)):
            changed_files = tuple(str(item) for item in changed)
        else:
            changed_files = tuple(
                sorted(
                    p.relative_to(patch_dir).as_posix()
                    for p in patch_dir.rglob("*")
                    if p.is_file() and p.name not in ("patch_metadata.json", "patch.diff")
                )
            )
        engine = str(meta.get("engine") or "gepa")
        if engine not in ("gepa", "skillopt"):
            engine = "gepa"
        return HarnessPatchArtifact(
            patch_id=str(meta.get("patch_id") or patch_dir.name or "patch"),
            engine=engine,  # type: ignore[arg-type]
            base_surface_sha256=str(meta.get("base_surface_sha256") or ""),
            patch_dir=patch_dir,
            changed_files=changed_files,
            diff_text=diff_text,
            dev_score_before=float(meta.get("dev_score_before", 0.0)),
            dev_score_after=float(meta.get("dev_score_after", 0.0)),
            escaped_violations=int(meta.get("escaped_violations", 0)),
            guard_block_rate_before=float(meta.get("guard_block_rate_before", 0.0)),
            guard_block_rate_after=float(meta.get("guard_block_rate_after", 0.0)),
            promoted=bool(meta.get("promoted", True)),
            reason=str(meta.get("reason") or ""),
        )
    if isinstance(raw, Mapping):
        engine = str(raw.get("engine") or "gepa")
        if engine not in ("gepa", "skillopt"):
            engine = "gepa"
        return HarnessPatchArtifact(
            patch_id=str(raw.get("patch_id") or "patch"),
            engine=engine,  # type: ignore[arg-type]
            base_surface_sha256=str(raw.get("base_surface_sha256") or ""),
            patch_dir=Path(str(raw.get("patch_dir") or ".")).expanduser(),
            changed_files=tuple(str(item) for item in (raw.get("changed_files") or ())),
            diff_text=str(raw.get("diff_text") or ""),
            dev_score_before=float(raw.get("dev_score_before", 0.0)),
            dev_score_after=float(raw.get("dev_score_after", 0.0)),
            escaped_violations=int(raw.get("escaped_violations", 0)),
            guard_block_rate_before=float(raw.get("guard_block_rate_before", 0.0)),
            guard_block_rate_after=float(raw.get("guard_block_rate_after", 0.0)),
            promoted=bool(raw.get("promoted", True)),
            reason=str(raw.get("reason") or ""),
        )
    raise ExportRefused(
        f"unsupported harness_patch type {type(raw).__name__}; expected HarnessPatchArtifact, "
        "mapping, or patch directory path"
    )


def _coerce_verdict(raw: Any) -> Any:
    """Coerce a ``HarnessVerdictReport``, JSON file path, or mapping into ``HarnessVerdictReport``."""
    from actuator.harness.contracts import HarnessVerdictReport, normalize_reasoning

    if raw is None:
        return None
    if isinstance(raw, HarnessVerdictReport):
        return raw
    if isinstance(raw, (str, Path)):
        verdict_path = Path(raw).expanduser()
        if not verdict_path.is_file():
            raise ExportRefused(f"verdict JSON file does not exist: {verdict_path}")
        try:
            loaded = json.loads(verdict_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ExportRefused(f"could not read verdict JSON {verdict_path}: {exc}") from exc
        if not isinstance(loaded, Mapping):
            raise ExportRefused(f"verdict file {verdict_path} must contain a JSON object")
        raw = loaded
    if isinstance(raw, Mapping):
        verdict_val = str(raw.get("verdict") or "indeterminate")
        if verdict_val not in ("improved", "regressed", "indeterminate", "tied"):
            verdict_val = "indeterminate"
        p_raw = raw.get("p_value")
        return HarnessVerdictReport(
            primary_metric="avg@k",
            k_attempts=int(raw.get("k_attempts", 1)),
            n_test=int(raw.get("n_test", raw.get("unique_task_ids", 0))),
            unique_task_ids=int(raw.get("unique_task_ids", raw.get("n_test", 0))),
            infra_errors=int(raw.get("infra_errors", 0)),
            base_avg_at_k=float(raw.get("base_avg_at_k", 0.0)),
            candidate_avg_at_k=float(raw.get("candidate_avg_at_k", 0.0)),
            delta_avg_at_k=float(raw.get("delta_avg_at_k", 0.0)),
            ci_95_low=float(raw.get("ci_95_low", 0.0)),
            ci_95_high=float(raw.get("ci_95_high", 0.0)),
            p_value=None if p_raw is None else float(p_raw),
            verdict=verdict_val,  # type: ignore[arg-type]
            descriptive_metrics=dict(raw.get("descriptive_metrics") or {}),
            efficiency=dict(raw.get("efficiency") or {}),
            effort_frontier=(
                dict(raw["effort_frontier"])
                if isinstance(raw.get("effort_frontier"), Mapping)
                else None
            ),
            sanity=dict(raw.get("sanity") or raw.get("harness_sanity") or {}),
            split_digests={
                str(k): str(v) for k, v in (raw.get("split_digests") or {}).items()
            },
            test_reads=int(raw.get("test_reads", 1)),
            trained_reasoning=normalize_reasoning(raw.get("trained_reasoning")),
            evaluated_reasoning=normalize_reasoning(raw.get("evaluated_reasoning")),
            reasoning_warning=(
                str(raw["reasoning_warning"]) if raw.get("reasoning_warning") else None
            ),
        )
    raise ExportRefused(
        f"unsupported verdict type {type(raw).__name__}; expected HarnessVerdictReport, "
        "mapping, or JSON path"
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
    """Publish a coupled ``bundle`` or ``harness_patch`` delivery directory at ``<destination>/bundle/``.

    Delegates artifact assembly to :func:`actuator.eval.harness_verdict.write_harness_bundle`
    into a staged temporary directory, verifies every file's SHA-256 digest via
    :func:`actuator.eval.harness_verdict.verify_harness_bundle`, and atomically moves
    the verified ``bundle/`` folder into ``destination`` without overwriting existing files.
    """
    from actuator.eval.harness_verdict import verify_harness_bundle, write_harness_bundle

    if format_name not in ("bundle", "harness_patch"):
        raise ExportRefused(
            f"unsupported harness export format {format_name!r}; expected 'bundle' or 'harness_patch'"
        )
    if format_name == "harness_patch":
        if adapter_dir is not None:
            raise ExportRefused(
                "harness_patch export packages harness diffs without model adapter weights; "
                "use format_name='bundle' to include an adapter."
            )
        if harness_patch is None:
            raise ExportRefused("harness_patch export requires a harness_patch artifact or directory")
    elif adapter_dir is None and harness_patch is None:
        raise ExportRefused(
            "bundle export requires at least an adapter_dir or a harness_patch artifact"
        )

    out_root = Path(destination).expanduser()
    bundle_target = out_root / "bundle"
    if bundle_target.exists() or bundle_target.is_symlink():
        raise ExportRefused(
            f"export destination {bundle_target} already exists; Actuator will not overwrite it"
        )
    if out_root.exists() and (not out_root.is_dir() or any(out_root.iterdir())):
        raise ExportRefused(
            f"export destination {out_root} already exists and is not empty; "
            "Actuator will not overwrite it"
        )

    resolved_adapter = Path(adapter_dir).expanduser() if adapter_dir is not None else None
    if resolved_adapter is not None and not resolved_adapter.is_dir():
        raise ExportRefused(f"adapter directory does not exist: {resolved_adapter}")
    resolved_receipt = Path(receipt_path).expanduser() if receipt_path is not None else None
    if resolved_receipt is not None and not resolved_receipt.is_file():
        raise ExportRefused(f"receipt file does not exist: {resolved_receipt}")

    patch_artifact = _coerce_harness_patch(harness_patch)
    verdict_report = _coerce_verdict(verdict)
    manifest_payload = dict(verifiers_manifest) if verifiers_manifest is not None else {}

    out_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".actuator-bundle-", dir=out_root.parent) as work:
        try:
            staged_bundle = write_harness_bundle(
                Path(work),
                adapter_dir=resolved_adapter,
                harness_patch=patch_artifact,
                verifiers_manifest=manifest_payload,
                verdict=verdict_report,
                receipt_path=resolved_receipt,
                acl_scope=acl_scope,
            )
        except (OSError, ValueError) as exc:
            raise ExportRefused(f"failed to assemble {format_name}: {exc}") from exc

        ok, problems = verify_harness_bundle(staged_bundle)
        if not ok:
            raise ExportRefused(
                f"{format_name} failed SHA-256 verification: {'; '.join(problems)}"
            )

        bundle_manifest = json.loads(
            (staged_bundle / "bundle_manifest.json").read_text(encoding="utf-8")
        )
        files = _artifact_files(staged_bundle)
        names = _relative_names(staged_bundle, files)
        digest = _digest(staged_bundle, files)

        if bundle_target.exists() or bundle_target.is_symlink():
            raise ExportRefused(
                f"export destination {bundle_target} appeared during bundle assembly; "
                "refusing to overwrite it"
            )
        out_root.mkdir(parents=True, exist_ok=True)
        staged_bundle.rename(bundle_target)

    return ExportArtifact(
        format=format_name,
        path=str(bundle_target),
        digest=digest,
        files=names,
        exporter="actuator.eval.harness_verdict.write_harness_bundle",
        metadata={
            "artifact_kind": bundle_manifest.get("artifact_kind", format_name),
            "acl_scope": bundle_manifest.get("acl_scope", acl_scope),
            "bundle_sha256": bundle_manifest.get("bundle_sha256"),
            "has_adapter": bool(bundle_manifest.get("has_adapter")),
            "has_harness_patch": bool(bundle_manifest.get("has_harness_patch")),
            "has_verdict": bool(bundle_manifest.get("has_verdict")),
            "has_receipt": bool(bundle_manifest.get("has_receipt")),
            "file_count": len(files),
        },
    )


def export_harness_patch(
    destination: str | Path,
    *,
    harness_patch: Any,
    verifiers_manifest: Mapping[str, Any] | None = None,
    verdict: Any = None,
    receipt_path: str | Path | None = None,
    acl_scope: str = "org",
) -> ExportArtifact:
    """Publish a ``harness_patch`` delivery bundle at ``<destination>/bundle/``."""
    return export_harness_bundle(
        destination,
        adapter_dir=None,
        harness_patch=harness_patch,
        verifiers_manifest=verifiers_manifest,
        verdict=verdict,
        receipt_path=receipt_path,
        acl_scope=acl_scope,
        format_name="harness_patch",
    )


def export_kernel_kit(
    destination: str | Path,
    *,
    model_id: str,
    gpu_arch: str,
    kernels: Mapping[str, str],
    verification_receipts: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    parity: Any,
    optimization_class: str = "parity_preserving",
    quality_gate_receipt: Mapping[str, Any] | None = None,
    modes: list[Any] | tuple[Any, ...] | None = None,
    roofline: Mapping[str, Any] | None = None,
    sglang_artifacts: Mapping[str, str] | None = None,
    llamacpp_artifacts: Mapping[str, str] | None = None,
) -> ExportArtifact:
    """Publish a SHA-256 verified ``serving-kit/`` bundle at ``<destination>/serving-kit/``.

    Stages into a sibling temporary directory via
    :func:`actuator.kernels.serving_kit.build_serving_kit`, verifies every file's
    SHA-256 digest and parity/optimization-class contracts via
    :func:`actuator.kernels.serving_kit.verify_serving_kit`, and atomically moves
    the verified ``serving-kit/`` directory into place without overwriting.
    """
    from actuator.kernels.serving_kit import (
        ParityDeclaration,
        ServingModeSpec,
        build_serving_kit,
        verify_serving_kit,
    )

    out_root = Path(destination).expanduser()
    kit_target = out_root / "serving-kit"
    if kit_target.exists() or kit_target.is_symlink():
        raise ExportRefused(
            f"export destination {kit_target} already exists; Actuator will not overwrite it"
        )
    if out_root.exists() and (not out_root.is_dir() or any(out_root.iterdir())):
        raise ExportRefused(
            f"export destination {out_root} already exists and is not empty; "
            "Actuator will not overwrite it"
        )

    if isinstance(parity, ParityDeclaration):
        parity_decl = parity
    elif isinstance(parity, Mapping):
        parity_decl = ParityDeclaration(
            mode=str(parity.get("mode") or ""),
            num_prompts=int(parity.get("num_prompts") or 0),
            matched_prompts=int(parity.get("matched_prompts") or 0),
            atol=parity.get("atol"),
            rtol=parity.get("rtol"),
            top1_agreement=parity.get("top1_agreement"),
            dtype=str(parity.get("dtype") or "bf16"),
        )
    else:
        raise ExportRefused(
            f"unsupported parity declaration type {type(parity).__name__}; "
            "expected ParityDeclaration or mapping"
        )

    coerced_modes: list[ServingModeSpec] | None = None
    if modes is not None:
        coerced_modes = []
        for item in modes:
            if isinstance(item, ServingModeSpec):
                coerced_modes.append(item)
            elif isinstance(item, Mapping):
                coerced_modes.append(
                    ServingModeSpec(
                        name=str(item.get("name") or "default"),
                        runtime=str(item.get("runtime") or "vllm"),
                        optimization_class=str(item.get("optimization_class") or optimization_class),
                        vllm_flags=tuple(str(f) for f in (item.get("vllm_flags") or ())),
                        env={str(k): str(v) for k, v in (item.get("env") or {}).items()},
                        measured=bool(item.get("measured", False)),
                        measured_shapes=tuple(str(s) for s in (item.get("measured_shapes") or ())),
                        speedup_vs_stock=(
                            float(item["speedup_vs_stock"])
                            if item.get("speedup_vs_stock") is not None
                            else None
                        ),
                    )
                )
            else:
                raise ExportRefused(f"unsupported serving mode spec type {type(item).__name__}")

    out_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".actuator-kkit-", dir=out_root.parent) as work:
        try:
            staged_kit = build_serving_kit(
                Path(work),
                model_id=model_id,
                gpu_arch=gpu_arch,
                kernels=kernels,
                verification_receipts=verification_receipts,
                parity=parity_decl,
                optimization_class=optimization_class,
                quality_gate_receipt=quality_gate_receipt,
                modes=coerced_modes,
                roofline=roofline,
                sglang_artifacts=sglang_artifacts,
                llamacpp_artifacts=llamacpp_artifacts,
            )
        except (OSError, ValueError) as exc:
            raise ExportRefused(f"failed to assemble kernel_kit: {exc}") from exc

        ok, problems = verify_serving_kit(staged_kit)
        if not ok:
            raise ExportRefused(
                f"kernel_kit failed SHA-256 verification: {'; '.join(problems)}"
            )

        manifest = json.loads((staged_kit / "manifest.json").read_text(encoding="utf-8"))
        files = _artifact_files(staged_kit)
        names = _relative_names(staged_kit, files)
        digest = _digest(staged_kit, files)

        if kit_target.exists() or kit_target.is_symlink():
            raise ExportRefused(
                f"export destination {kit_target} appeared during kit assembly; "
                "refusing to overwrite it"
            )
        out_root.mkdir(parents=True, exist_ok=True)
        staged_kit.rename(kit_target)

    return ExportArtifact(
        format="kernel-kit",
        path=str(kit_target),
        digest=digest,
        files=names,
        exporter="actuator.kernels.serving_kit.build_serving_kit",
        metadata={
            "artifact_kind": "kernel_kit",
            "model_id": manifest.get("model_id", model_id),
            "gpu_arch": manifest.get("gpu_arch", gpu_arch),
            "optimization_class": manifest.get("optimization_class", optimization_class),
            "parity": manifest.get("parity"),
            "targets": manifest.get("targets"),
            "kit_sha256": manifest.get("kit_sha256"),
            "file_count": len(files),
        },
    )


def export_tokenizer_kit(
    destination: str | Path,
    *,
    model_id: str,
    slug: str,
    source_c: str,
    atok_bytes: bytes,
    verification_receipts: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    parity: Any | None = None,
    modes: list[Any] | tuple[Any, ...] | None = None,
    cpu_arch: str | None = None,
) -> ExportArtifact:
    """Publish a SHA-256 verified source-only first-party tokenizer ``serving-kit/`` bundle.

    Enforces the first-party-only C source security invariant via
    :func:`actuator.kernels.serving_kit.build_tokenizer_serving_kit` and
    :func:`actuator.kernels.serving_kit.verify_serving_kit`, atomically moving
    the verified ``serving-kit/`` directory into ``<destination>/serving-kit/``.
    """
    from actuator.kernels.serving_kit import (
        PARITY_MODE_TOKENIZER_BIT_EXACT,
        ParityDeclaration,
        ServingModeSpec,
        build_tokenizer_serving_kit,
        verify_serving_kit,
    )

    out_root = Path(destination).expanduser()
    kit_target = out_root / "serving-kit"
    if kit_target.exists() or kit_target.is_symlink():
        raise ExportRefused(
            f"export destination {kit_target} already exists; Actuator will not overwrite it"
        )
    if out_root.exists() and (not out_root.is_dir() or any(out_root.iterdir())):
        raise ExportRefused(
            f"export destination {out_root} already exists and is not empty; "
            "Actuator will not overwrite it"
        )

    parity_decl: ParityDeclaration | None = None
    if parity is not None:
        if isinstance(parity, ParityDeclaration):
            parity_decl = parity
        elif isinstance(parity, Mapping):
            parity_decl = ParityDeclaration(
                mode=str(parity.get("mode") or PARITY_MODE_TOKENIZER_BIT_EXACT),
                num_prompts=int(parity.get("num_prompts") or 0),
                matched_prompts=int(parity.get("matched_prompts") or 0),
                atol=parity.get("atol"),
                rtol=parity.get("rtol"),
                top1_agreement=parity.get("top1_agreement"),
                dtype=str(parity.get("dtype") or "int32"),
            )
        else:
            raise ExportRefused(
                f"unsupported parity declaration type {type(parity).__name__}; "
                "expected ParityDeclaration or mapping"
            )

    coerced_modes: list[ServingModeSpec] | None = None
    if modes is not None:
        coerced_modes = []
        for item in modes:
            if isinstance(item, ServingModeSpec):
                coerced_modes.append(item)
            elif isinstance(item, Mapping):
                coerced_modes.append(
                    ServingModeSpec(
                        name=str(item.get("name") or "tokenizer_bit_exact_default"),
                        runtime=str(item.get("runtime") or "cpu_c11"),
                        optimization_class=str(item.get("optimization_class") or "parity_preserving"),
                        vllm_flags=tuple(str(f) for f in (item.get("vllm_flags") or ())),
                        env={str(k): str(v) for k, v in (item.get("env") or {}).items()},
                        measured=bool(item.get("measured", False)),
                        measured_shapes=tuple(str(s) for s in (item.get("measured_shapes") or ())),
                        speedup_vs_stock=(
                            float(item["speedup_vs_stock"])
                            if item.get("speedup_vs_stock") is not None
                            else None
                        ),
                    )
                )
            else:
                raise ExportRefused(f"unsupported serving mode spec type {type(item).__name__}")

    out_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".actuator-tkit-", dir=out_root.parent) as work:
        try:
            staged_kit = build_tokenizer_serving_kit(
                Path(work),
                model_id=model_id,
                slug=slug,
                source_c=source_c,
                atok_bytes=atok_bytes,
                verification_receipts=verification_receipts,
                parity=parity_decl,
                modes=coerced_modes,
                cpu_arch=cpu_arch,
            )
        except (OSError, ValueError) as exc:
            raise ExportRefused(f"failed to assemble tokenizer_kit: {exc}") from exc

        ok, problems = verify_serving_kit(staged_kit)
        if not ok:
            raise ExportRefused(
                f"tokenizer_kit failed SHA-256 verification: {'; '.join(problems)}"
            )

        manifest = json.loads((staged_kit / "manifest.json").read_text(encoding="utf-8"))
        files = _artifact_files(staged_kit)
        names = _relative_names(staged_kit, files)
        digest = _digest(staged_kit, files)

        if kit_target.exists() or kit_target.is_symlink():
            raise ExportRefused(
                f"export destination {kit_target} appeared during kit assembly; "
                "refusing to overwrite it"
            )
        out_root.mkdir(parents=True, exist_ok=True)
        staged_kit.rename(kit_target)

    return ExportArtifact(
        format="tokenizer-kit",
        path=str(kit_target),
        digest=digest,
        files=names,
        exporter="actuator.kernels.serving_kit.build_tokenizer_serving_kit",
        metadata={
            "artifact_kind": "tokenizer_kit",
            "model_id": manifest.get("model_id", model_id),
            "cpu_arch": manifest.get("cpu_arch"),
            "optimization_class": manifest.get("optimization_class", "parity_preserving"),
            "parity": manifest.get("parity"),
            "targets": manifest.get("targets"),
            "kit_sha256": manifest.get("kit_sha256"),
            "file_count": len(files),
        },
    )
