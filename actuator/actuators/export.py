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
    "export_mlx",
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
