"""Strictly linear multi-stage ``PipelineRecipe`` schema and runner.

Composes Actuator's modular blocks (``train``, ``merge``, ``surgery``, ``rotate``,
``prune``, ``export``, ``recover``, ``draft_head``, ``eval``) in a fixed linear
sequence with zero YAML conditionals and zero DAG engine complexity.

Every run validates compatibility and stage ordering through
:func:`actuator.recipes.compat.validate_sequence` before touching disk or
downloading weights, tracks both ``current_artifact`` and ``reference_16bit``
across stages, writes digest-verified ``stage_receipt.json`` files for clean
resumption, and seals the final run into ``receipt.json``
(``schema: "actuator.pipeline/v1"``).

Zero top-level ``torch`` imports and zero ``actuator.server`` imports.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator

from actuator.audit.evidence import digest_file, digest_problems, write_with_digest
from actuator.errors import ActuatorRefusal
from actuator.recipes import compat
from actuator.recipes.compat import ArtifactKind, CompatReport
from actuator.recipes.hardware import Machine
from actuator.recipes.schema import FieldProblem, RecipeValidationError

__all__ = [
    "PIPELINE_PLAN_SCHEMA",
    "PIPELINE_RECIPE_FILE",
    "PIPELINE_SCHEMA",
    "STAGE_RECEIPT_SCHEMA",
    "DraftHeadStage",
    "EvalStage",
    "ExportStage",
    "MergeStage",
    "PipelineContext",
    "PipelineRecipe",
    "PruneStage",
    "RecoverStage",
    "RotateStage",
    "StageExecutor",
    "StageResult",
    "StageSpec",
    "SurgeryStage",
    "TrainStage",
    "is_pipeline_document",
    "load_pipeline_recipe",
    "refuse_overwrite_input_overlap",
    "run_pipeline_recipe",
]

PIPELINE_SCHEMA = "actuator.pipeline/v1"
PIPELINE_PLAN_SCHEMA = "actuator.pipeline.plan/v1"
STAGE_RECEIPT_SCHEMA = "actuator.pipeline.stage/v1"
PIPELINE_RECIPE_FILE = "pipeline.yaml"
PHASES_FILE = "phases.jsonl"
STAGE_RECEIPT_FILE = "stage_receipt.json"
PIPELINE_RECEIPT_FILE = "receipt.json"


class _StrictStage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class TrainStage(_StrictStage):
    """Gradient weight training stage (concise flags or embedded ApplianceRecipe sections)."""

    kind: Literal["train"] = "train"
    method: Literal["sft", "dpo", "distill", "kto", "orpo", "grpo", "reward", "abliterate"] = "sft"
    dataset: str | None = None
    steps: int | None = Field(default=None, gt=0)
    epochs: int | None = Field(default=None, gt=0)
    engine: Literal["actuator", "trl", "unsloth", "mlx"] | None = None
    quantization: Literal["nf4", "affine4"] | None = None
    qat_scheme: str | None = None
    qat_warmup_steps: int | None = Field(default=None, ge=0)
    fp8_training: Literal["tensorwise", "rowwise"] | None = None
    export_mode: Literal["adapter", "merged"] = "adapter"
    eval_mode: Literal["fast", "strict", "none"] = "fast"
    strict_gate: bool = False
    canary: bool = False
    judge: str | None = None
    lora: dict[str, Any] | bool | None = None
    training: dict[str, Any] | None = None
    transform: dict[str, Any] | None = None
    budget: dict[str, Any] | None = None
    control: dict[str, Any] | None = None
    preserve: list[dict[str, Any]] = Field(default_factory=list)
    trainer_args: dict[str, Any] = Field(default_factory=dict)
    lora_args: dict[str, Any] = Field(default_factory=dict)
    model_args: dict[str, Any] = Field(default_factory=dict)
    engine_args: dict[str, Any] = Field(default_factory=dict)


class MergeStage(_StrictStage):
    """Merge a LoRA adapter onto its 16-bit base, or run a mergekit blend."""

    kind: Literal["merge"] = "merge"
    mode: Literal["adapter", "mergekit"] = "adapter"
    method: Literal["linear", "slerp", "ties", "dare_ties"] | None = None
    weight: float | None = Field(default=None, ge=0.0, le=1.0)
    config: str | dict[str, Any] | None = None
    base_model: str | None = None


class SurgeryStage(_StrictStage):
    """Directional weight surgery (for example refusal removal on 16-bit weights)."""

    kind: Literal["surgery"] = "surgery"
    method: str = "heretic"
    params: dict[str, Any] = Field(default_factory=dict)


class RotateStage(_StrictStage):
    """Offline orthogonal weight rotation (SpinQuant R1/R2) emitting 16-bit HF weights."""

    kind: Literal["rotate"] = "rotate"
    rotations: tuple[Literal["r1", "r2"], ...] = ("r1", "r2")
    transform_type: Literal["hadamard", "random-hadamard"] = "hadamard"
    block_size: int | Literal["auto"] = "auto"
    strip_quantization_config: bool = True

    @field_validator("rotations", mode="before")
    @classmethod
    def _coerce_rotations(cls, value: Any) -> Any:
        if isinstance(value, str):
            return tuple(part.strip().lower() for part in value.split(",") if part.strip())
        if isinstance(value, (list, tuple)):
            return tuple(str(part).strip().lower() for part in value)
        return value


class PruneStage(_StrictStage):
    """Structural MoE expert pruning (REAP) emitting a 16-bit HF checkpoint."""

    kind: Literal["prune"] = "prune"
    method: Literal["reap"] = "reap"
    keep_ratio: float = Field(default=0.75, gt=0.0, lt=1.0)
    calibration_data: str | None = None
    calibration_samples: int = Field(default=512, gt=0)


class ExportStage(_StrictStage):
    """Write a deployable runtime artifact for GGUF, vLLM, MLX, or TorchAO."""

    kind: Literal["export"] = "export"
    runtime: Literal["gguf", "vllm", "mlx", "torchao"]

    # GGUF options
    quant: str | tuple[str, ...] | None = None
    target_vram: str | None = None
    max_kld: float | None = Field(default=None, gt=0.0)
    context: int | None = Field(default=None, gt=0)
    kv_quant: str | int | None = None
    kv_quant_v: str | None = None
    cpu_moe: int | Literal["auto"] | None = None
    imatrix: bool = False
    imatrix_path: str | None = None
    calibration_mode: Literal["full", "assistant-dense", "assistant-masked"] = "full"
    calibration_data: str | None = None
    calibration_mix: float = Field(default=0.3, ge=0.0, le=1.0)
    eval_data: str | None = None
    no_nextn: bool = False
    mtp: bool = False
    ollama: str | None = None
    no_judge: bool = False
    converter: str | None = None

    # vLLM (llm-compressor) options
    scheme: str | None = None
    pre_transform: str = "none"
    algorithm: str = "rtn"
    fp4: bool = False

    # Apple Silicon MLX (mlx-lm) options
    mlx_method: str = "convert"
    q_bits: int | None = None
    q_mode: str = "affine"
    q_group_size: int | None = None
    quant_predicate: str | None = None
    target_bpw: float | None = Field(default=None, gt=0.0)
    dwq_cache_targets: bool = True
    awq_cached: bool = False

    # TorchAO options
    as_trained: bool = False


class RecoverStage(_StrictStage):
    """Training-free post-quantization recovery adapter (EoRA on compressed-tensors)."""

    kind: Literal["recover"] = "recover"
    method: Literal["eora"] = "eora"
    rank: int = Field(default=64, gt=0)
    calibration_data: str | None = None
    calibration_samples: int = Field(default=512, gt=0)


class DraftHeadStage(_StrictStage):
    """Speculative draft-head training (EAGLE-3 or MTP) against frozen final weights."""

    kind: Literal["draft_head"] = "draft_head"
    method: Literal["eagle3", "mtp"] = "eagle3"
    data: str | None = None
    gguf_out: str | None = None
    epochs: int | None = Field(default=None, gt=0)
    steps: int | None = Field(default=None, gt=0)


class EvalStage(_StrictStage):
    """Quantized / paired verdict evaluation against the preserved 16-bit reference."""

    kind: Literal["eval"] = "eval"
    eval: str | tuple[str, ...] = "quantized"
    runtime: Literal["auto", "gguf", "vllm", "torchao", "mlx"] = "auto"
    kv_quant: str | int | None = None
    context: int | None = Field(default=None, gt=0)
    cpu_moe: int | Literal["auto"] | None = None
    data: str | None = None
    against: str | None = None
    strict_gate: bool = False


StageSpec = Annotated[
    Union[
        TrainStage,
        MergeStage,
        SurgeryStage,
        RotateStage,
        PruneStage,
        ExportStage,
        RecoverStage,
        DraftHeadStage,
        EvalStage,
    ],
    Field(discriminator="kind"),
]


class PipelineRecipe(BaseModel):
    """Strictly linear multi-stage transformation/compression recipe."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    name: str | None = None
    model: str = Field(min_length=1)
    calibration_data: str | None = None
    eval_data: str | None = None
    stages: list[StageSpec] = Field(min_length=1)

    _source: str = PrivateAttr(default="<pipeline>")
    _source_sha256: str | None = PrivateAttr(default=None)


def is_pipeline_document(parsed: Any) -> bool:
    """Return True when a parsed YAML/TOML/JSON document declares a linear ``PipelineRecipe``."""
    return isinstance(parsed, Mapping) and "stages" in parsed


def _validation_problems(exc: ValidationError) -> tuple[FieldProblem, ...]:
    problems: list[FieldProblem] = []
    for err in exc.errors():
        loc = err.get("loc", ())
        path = ""
        for part in loc:
            if isinstance(part, int):
                path += f"[{part}]"
            else:
                path += f".{part}" if path else str(part)
        kind = err.get("type", "")
        msg = err.get("msg", "invalid value")
        if kind == "extra_forbidden":
            msg = "unknown key in pipeline recipe"
        elif kind == "missing":
            msg = "missing required key"
        problems.append(FieldProblem(path=path or "<document>", message=msg))
    return tuple(problems)


def load_pipeline_recipe(path_or_dict: str | Path | Mapping[str, Any] | PipelineRecipe) -> PipelineRecipe:
    """Load and strictly validate a ``PipelineRecipe`` from a file path or mapping."""
    if isinstance(path_or_dict, PipelineRecipe):
        return path_or_dict

    source = "<pipeline>"
    raw_bytes: bytes | None = None
    if isinstance(path_or_dict, Mapping):
        document: Any = dict(path_or_dict)
    else:
        path = Path(path_or_dict)
        source = str(path)
        try:
            raw_bytes = path.read_bytes()
            text = raw_bytes.decode("utf-8")
        except OSError as exc:
            raise RecipeValidationError(
                source, (FieldProblem(path="<file>", message=f"cannot be read: {exc.strerror}"),)
            ) from None
        except UnicodeDecodeError as exc:
            raise RecipeValidationError(
                source, (FieldProblem(path="<file>", message=f"is not UTF-8 text: {exc}"),)
            ) from None

        if path.suffix.lower() == ".toml":
            try:
                document = tomllib.loads(text)
            except tomllib.TOMLDecodeError as exc:
                raise RecipeValidationError(
                    source,
                    (FieldProblem(path="<toml>", message=f"invalid TOML: {exc}"),),
                ) from None
        else:
            try:
                document = yaml.safe_load(text)
            except yaml.YAMLError as exc:
                raise RecipeValidationError(
                    source,
                    (FieldProblem(path="<yaml>", message=f"invalid YAML: {exc}"),),
                ) from None

    if not is_pipeline_document(document):
        raise RecipeValidationError(
            source,
            (
                FieldProblem(
                    path="<document>",
                    message="pipeline recipes must be a mapping containing a non-empty 'stages' list",
                ),
            ),
        )

    try:
        recipe = PipelineRecipe(**dict(document))
    except ValidationError as exc:
        raise RecipeValidationError(source, _validation_problems(exc)) from None

    recipe._source = source
    if raw_bytes is not None:
        recipe._source_sha256 = "sha256:" + hashlib.sha256(raw_bytes).hexdigest()
    return recipe


@dataclass
class PipelineContext:
    """Mutable artifact handoff state threaded across linear pipeline stages."""

    current_artifact: str
    reference_16bit: str | None = None
    stage_outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    current_kind: ArtifactKind = "hf-16bit"
    calibration_data: str | None = None
    eval_data: str | None = None
    export_anyway: bool = False
    out_dir: Path | None = None
    run_dir: Path | None = None
    has_downstream_eval: bool = False


@dataclass(frozen=True)
class StageResult:
    """Normalized return value from a stage executor."""

    artifact: str
    artifact_kind: ArtifactKind
    reference_16bit: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


StageExecutor = Callable[[StageSpec, PipelineContext, Path], StageResult | Mapping[str, Any] | str | Path]


_MAX_FULL_HASH_BYTES = 64 * 1024 * 1024
_HERETIC_RESERVED_PARAMS: frozenset[str] = frozenset(
    {"model", "model_commit", "save_directory", "model_action", "export_strategy", "checkpoint_action"}
)
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _data_fingerprint(ref: str | None) -> dict[str, Any] | None:
    """Return a canonical path + content fingerprint for a local data/config file, or its raw ref."""
    if ref is None:
        return None
    text = str(ref).strip()
    if not text:
        return None
    path = Path(text).expanduser()
    if path.is_file():
        resolved = path.resolve()
        try:
            st = resolved.stat()
            if st.st_size <= _MAX_FULL_HASH_BYTES:
                content_sha = digest_file(resolved)
            else:
                hasher = hashlib.sha256()
                hasher.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
                with resolved.open("rb") as stream:
                    hasher.update(stream.read(1024 * 1024))
                    stream.seek(max(0, st.st_size - 1024 * 1024))
                    hasher.update(stream.read(1024 * 1024))
                content_sha = "sha256:" + hasher.hexdigest()
        except OSError:
            content_sha = None
        return {"path": str(resolved), "sha256": content_sha}
    if path.is_dir():
        return {"path": str(path.resolve()), "is_dir": True}
    return {"ref": text}


def _stage_effective_data_bindings(
    stage: StageSpec,
    context: PipelineContext | None,
    *,
    has_downstream_eval: bool = False,
) -> dict[str, Any]:
    """Effective data/file inputs consumed by ``stage`` (including inherited pipeline files)."""
    bindings: dict[str, Any] = {}
    if stage.kind == "train":
        ds = stage.dataset
        if ds is None and isinstance(stage.transform, Mapping):
            raw_ds = stage.transform.get("dataset")
            ds = str(raw_ds) if raw_ds is not None else None
        if ds:
            bindings["dataset"] = _data_fingerprint(ds)
    elif stage.kind == "merge":
        if isinstance(stage.config, str) and stage.config:
            bindings["config"] = _data_fingerprint(stage.config)
        if stage.base_model:
            bindings["base_model"] = _data_fingerprint(stage.base_model)
    elif stage.kind == "prune":
        cal = stage.calibration_data or (context.calibration_data if context is not None else None)
        if cal:
            bindings["calibration_data"] = _data_fingerprint(cal)
    elif stage.kind == "export":
        cal = stage.calibration_data or (context.calibration_data if context is not None else None)
        if cal:
            bindings["calibration_data"] = _data_fingerprint(cal)
        if stage.imatrix_path:
            bindings["imatrix_path"] = _data_fingerprint(stage.imatrix_path)
        ev = stage.eval_data or (context.eval_data if context is not None else None)
        uses_eval = (
            stage.runtime == "gguf"
            and not stage.no_judge
            and (not has_downstream_eval or stage.max_kld is not None)
        )
        if ev and uses_eval:
            bindings["eval_data"] = _data_fingerprint(ev)
    elif stage.kind == "recover":
        cal = stage.calibration_data or (context.calibration_data if context is not None else None)
        if cal:
            bindings["calibration_data"] = _data_fingerprint(cal)
    elif stage.kind == "draft_head":
        if stage.data:
            bindings["data"] = _data_fingerprint(stage.data)
    elif stage.kind == "eval":
        ev = stage.data or (context.eval_data if context is not None else None)
        if ev:
            bindings["eval_data"] = _data_fingerprint(ev)
        if context is not None and context.calibration_data:
            bindings["calibration_data"] = _data_fingerprint(context.calibration_data)
        if stage.against:
            bindings["against"] = _data_fingerprint(stage.against)
    return bindings


def _stage_config_digest(
    stage: StageSpec,
    *,
    context: PipelineContext | None = None,
    has_downstream_eval: bool = False,
) -> str:
    bindings = _stage_effective_data_bindings(
        stage, context, has_downstream_eval=has_downstream_eval
    )
    if bindings:
        obj: Any = {
            "stage": stage.model_dump(mode="json"),
            "data_bindings": bindings,
        }
    else:
        obj = stage.model_dump(mode="json")
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _collect_local_input_paths(
    recipe: PipelineRecipe,
    *,
    recipe_path: Path | None = None,
) -> list[tuple[str, Path]]:
    """Collect every existing local input file or directory referenced by a pipeline recipe."""
    from actuator.actuators.quantize import is_hub_repo_id

    found: list[tuple[str, Path]] = []

    def _add(label: str, raw: Any) -> None:
        if raw is None or not isinstance(raw, (str, Path)):
            return
        text = str(raw).strip()
        if not text or text.startswith("<") or is_hub_repo_id(text):
            return
        candidate = Path(text).expanduser()
        if candidate.exists():
            found.append((label, candidate))

    if recipe_path is not None:
        _add("recipe", recipe_path)
    elif recipe._source and not recipe._source.startswith("<"):
        _add("recipe", recipe._source)
    _add("model", recipe.model)
    _add("calibration_data", recipe.calibration_data)
    _add("eval_data", recipe.eval_data)
    for idx, stage in enumerate(recipe.stages, start=1):
        prefix = f"stages[{idx - 1}]"
        for field_name in (
            "dataset",
            "calibration_data",
            "eval_data",
            "data",
            "against",
            "base_model",
            "imatrix_path",
            "converter",
        ):
            _add(f"{prefix}.{field_name}", getattr(stage, field_name, None))
        if stage.kind == "merge" and isinstance(stage.config, str):
            _add(f"{prefix}.config", stage.config)
        if stage.kind == "train" and isinstance(stage.transform, Mapping):
            _add(f"{prefix}.transform.dataset", stage.transform.get("dataset"))
    return found


def refuse_overwrite_input_overlap(
    out_dir: str | Path,
    recipe: PipelineRecipe,
    *,
    recipe_path: Path | None = None,
) -> None:
    """Refuse ``--overwrite`` when ``out_dir`` equals, contains, or lies inside a pipeline input."""
    out_resolved = Path(out_dir).expanduser().resolve()
    for label, inp in _collect_local_input_paths(recipe, recipe_path=recipe_path):
        try:
            inp_resolved = inp.expanduser().resolve()
        except OSError:
            continue
        same = out_resolved == inp_resolved
        contains_input = inp_resolved.is_relative_to(out_resolved)
        inside_input = inp_resolved.is_dir() and out_resolved.is_relative_to(inp_resolved)
        if same or contains_input or inside_input:
            if same:
                relation = "is the same path as"
            elif contains_input:
                relation = "is an ancestor of"
            else:
                relation = "lies inside"
            raise ActuatorRefusal(
                f"Refusing --overwrite on {out_dir}: --out ({out_resolved}) {relation} pipeline "
                f"input `{label}` ({inp_resolved}), so deleting --out would destroy or corrupt "
                f"your inputs. Choose a separate --out directory. Nothing was deleted.",
                code="refused",
                facts={
                    "out": str(out_resolved),
                    "input": str(inp_resolved),
                    "field": label,
                },
            )


def _canonicalize_artifact_str(value: str, stage_dir: Path) -> str:
    """Normalize local artifact paths to resolved absolute paths while preserving Hub repo IDs."""
    resolved = _resolve_artifact_path(value, stage_dir)
    if resolved is None:
        return value
    return str(resolved.resolve())


def _has_downstream_eval(stages: list[StageSpec], current_idx_1based: int) -> bool:
    """Return True when an explicit ``eval`` stage follows ``current_idx_1based`` before any
    subsequent stage that replaces the active artifact."""
    for later in stages[current_idx_1based:]:
        if later.kind == "eval":
            return True
        if later.kind in {"train", "merge", "surgery", "rotate", "prune", "export"}:
            return False
    return False


def _expected_stage_kind(stage: StageSpec, current_kind: ArtifactKind) -> ArtifactKind:
    if stage.kind == "train":
        if stage.export_mode == "merged" or stage.engine == "mlx" or stage.lora is False:
            return "hf-16bit"
        return "peft-adapter"
    if stage.kind in {"merge", "surgery", "rotate", "prune"}:
        return "hf-16bit"
    if stage.kind == "export":
        return {
            "gguf": "gguf",
            "vllm": "compressed-tensors",
            "mlx": "mlx",
            "torchao": "torchao",
        }[stage.runtime]
    if stage.kind == "recover":
        return "peft-adapter"
    if stage.kind == "draft_head":
        return "draft-head"
    return current_kind


def _append_phase(out_dir: Path, stage_id: str, stage_kind: str, state: str) -> None:
    row = {
        "phase": stage_id,
        "stage_kind": stage_kind,
        "state": state,
        "at": datetime.now(UTC).isoformat(),
        "bytes_done": None,
        "bytes_total": None,
    }
    with (out_dir / PHASES_FILE).open("a", buffering=1, encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")


def _normalize_stage_result(
    raw: StageResult | Mapping[str, Any] | str | Path,
    stage: StageSpec,
    context: PipelineContext,
) -> StageResult:
    default_kind = _expected_stage_kind(stage, context.current_kind)
    if isinstance(raw, StageResult):
        return raw
    if isinstance(raw, (str, Path)):
        return StageResult(artifact=str(raw), artifact_kind=default_kind)
    if isinstance(raw, Mapping):
        artifact = str(raw.get("artifact", context.current_artifact))
        kind = raw.get("artifact_kind", default_kind)
        ref = raw.get("reference_16bit")
        meta = dict(raw.get("metadata") or {})
        return StageResult(
            artifact=artifact,
            artifact_kind=kind,
            reference_16bit=str(ref) if ref is not None else None,
            metadata=meta,
        )
    raise TypeError(f"stage executor returned unsupported type {type(raw).__name__}")


def _resolve_artifact_path(output_artifact: str, stage_dir: Path) -> Path | None:
    """Resolve a recorded ``output_artifact`` to a local path, or ``None`` for a Hub repo ID."""
    from actuator.actuators.quantize import is_hub_repo_id

    if is_hub_repo_id(output_artifact):
        return None
    candidate = Path(output_artifact).expanduser()
    if candidate.is_absolute():
        return candidate
    in_stage = stage_dir / candidate
    if in_stage.exists():
        return in_stage
    return candidate


def _compute_artifact_digest(output_artifact: str, stage_dir: Path) -> str | None:
    """Compute a deterministic digest over a local stage output file or directory."""
    target = _resolve_artifact_path(output_artifact, stage_dir)
    if target is None or not target.exists():
        return None
    if target.is_file():
        return digest_file(target)
    if not target.is_dir():
        return None

    stage_resolved = stage_dir.resolve()
    target_resolved = target.resolve()
    if target_resolved != stage_resolved:
        files = tuple(sorted(p for p in target_resolved.rglob("*") if p.is_file()))
        if not files:
            return "sha256:empty-dir"
        from actuator.actuators.export import inspect_artifact

        return inspect_artifact(target_resolved).digest

    excluded = {STAGE_RECEIPT_FILE, f"{STAGE_RECEIPT_FILE}.sha256"}
    files = tuple(
        sorted(
            p
            for p in target_resolved.rglob("*")
            if p.is_file() and not (p.parent == target_resolved and p.name in excluded)
        )
    )
    if not files:
        return "sha256:empty-dir"
    hasher = hashlib.sha256()
    for path in files:
        rel = path.relative_to(target_resolved).as_posix().encode("utf-8")
        hasher.update(struct.pack("<Q", len(rel)))
        hasher.update(rel)
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                hasher.update(chunk)
    return "sha256:" + hasher.hexdigest()


def _models_match(saved_model: str, requested_model: str) -> bool:
    if saved_model == requested_model:
        return True
    p1 = Path(saved_model).expanduser()
    p2 = Path(requested_model).expanduser()
    if p1.exists() and p2.exists():
        try:
            return p1.resolve() == p2.resolve()
        except OSError:
            return False
    return False


def _verify_resumable_stage(
    receipt_path: Path,
    expected_stage_id: str,
    expected_kind: str,
    expected_config_sha: str,
) -> dict[str, Any] | None:
    """Return verified stage receipt payload if intact and matching, else None."""
    if not receipt_path.is_file():
        return None
    if digest_problems(receipt_path):
        return None
    try:
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if (
        data.get("schema") != STAGE_RECEIPT_SCHEMA
        or data.get("stage_id") != expected_stage_id
        or data.get("kind") != expected_kind
        or data.get("stage_config_sha256") != expected_config_sha
    ):
        return None
    output_artifact = data.get("output_artifact")
    if not isinstance(output_artifact, str) or not output_artifact:
        return None
    stage_dir = receipt_path.parent
    resolved_artifact = _resolve_artifact_path(output_artifact, stage_dir)
    if resolved_artifact is not None and not resolved_artifact.exists():
        return None
    recorded_digest = data.get("artifact_digest")
    if isinstance(recorded_digest, str) and recorded_digest:
        current_digest = _compute_artifact_digest(output_artifact, stage_dir)
        if current_digest != recorded_digest:
            return None
    if expected_kind == "eval":
        recorded_q_sha = data.get("quantized_sha256")
        q_file = stage_dir / "quantized.json"
        if not q_file.is_file() and resolved_artifact is not None and resolved_artifact.is_dir():
            q_file = resolved_artifact / "quantized.json"
        if (
            isinstance(recorded_q_sha, str)
            and recorded_q_sha
            and (
                not q_file.is_file()
                or digest_problems(q_file)
                or digest_file(q_file) != recorded_q_sha
            )
        ):
            return None
    return data


def _apply_stage_to_context(
    context: PipelineContext,
    stage: StageSpec,
    stage_id: str,
    stage_dir: Path,
    receipt_path: Path,
    result: StageResult,
) -> None:
    stage_cal = getattr(stage, "calibration_data", None)
    if stage_cal:
        context.calibration_data = str(stage_cal)
    if stage.kind == "train":
        context.run_dir = stage_dir
    if stage.kind == "eval":
        context.stage_outputs[stage_id] = {
            "artifact": result.artifact,
            "artifact_kind": context.current_kind,
            "stage_dir": str(stage_dir),
            "receipt_path": str(receipt_path),
            "metadata": dict(result.metadata),
        }
        return

    context.current_artifact = result.artifact
    context.current_kind = result.artifact_kind
    if result.reference_16bit is not None:
        context.reference_16bit = result.reference_16bit
    elif result.artifact_kind == "hf-16bit":
        context.reference_16bit = result.artifact

    context.stage_outputs[stage_id] = {
        "artifact": result.artifact,
        "artifact_kind": result.artifact_kind,
        "stage_dir": str(stage_dir),
        "receipt_path": str(receipt_path),
        "metadata": dict(result.metadata),
    }


# ---------------------------------------------------------------------------
# Default lazy stage executors (zero top-level torch / heavy imports)
# ---------------------------------------------------------------------------


def _default_train_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, TrainStage)
    if stage.qat_warmup_steps is not None:
        raise ActuatorRefusal(
            "`train.qat_warmup_steps` is not yet supported in this release. "
            "Remove `qat_warmup_steps` from the `train` stage.",
            code="unsupported_stage",
            facts={"stage_kind": stage.kind, "field": "qat_warmup_steps"},
        )
    if stage.fp8_training is not None:
        raise ActuatorRefusal(
            "`train.fp8_training` is not yet supported in this release. "
            "Remove `fp8_training` from the `train` stage.",
            code="unsupported_stage",
            facts={"stage_kind": stage.kind, "field": "fp8_training"},
        )
    from actuator.actuators import quantize
    from actuator.actuators.quantize import kept_model
    from actuator.recipes.pipeline import run_pipeline
    from actuator.recipes.schema import parse_recipe

    doc: dict[str, Any] = {
        "model": context.current_artifact,
        "report": str(stage_dir),
        "eval_mode": stage.eval_mode,
        "export_mode": stage.export_mode,
        "strict_gate": stage.strict_gate,
        "canary": stage.canary,
    }
    if stage.judge is not None:
        doc["judge"] = stage.judge
    if stage.quantization is not None:
        doc["quantization"] = stage.quantization
    if stage.lora is not None and stage.lora is not False:
        doc["lora"] = {} if stage.lora is True else dict(stage.lora)
    transform_doc = dict(stage.transform or {"kind": stage.method})
    if stage.dataset is not None and "dataset" not in transform_doc:
        transform_doc["dataset"] = stage.dataset
    doc["transform"] = transform_doc
    if stage.budget is not None:
        doc["budget"] = dict(stage.budget)
    elif stage.steps is not None or stage.epochs is not None:
        budget_doc: dict[str, Any] = {}
        if stage.steps is not None:
            budget_doc["steps"] = stage.steps
        if stage.epochs is not None:
            budget_doc["epochs"] = stage.epochs
        doc["budget"] = budget_doc
    training_doc = dict(stage.training or {})
    if stage.engine is not None and "engine" not in training_doc:
        training_doc["engine"] = stage.engine
    if stage.qat_scheme is not None and "qat_scheme" not in training_doc:
        training_doc["qat_scheme"] = stage.qat_scheme
    if training_doc:
        doc["training"] = training_doc
    if stage.control is not None:
        doc["control"] = dict(stage.control)
    if stage.preserve:
        doc["preserve"] = list(stage.preserve)
    if stage.trainer_args:
        doc["trainer_args"] = dict(stage.trainer_args)
    if stage.lora_args:
        doc["lora_args"] = dict(stage.lora_args)
    if stage.model_args:
        doc["model_args"] = dict(stage.model_args)
    if stage.engine_args:
        doc["engine_args"] = dict(stage.engine_args)

    parsed = parse_recipe(doc, source=f"{stage_dir.name}:train")
    run_pipeline(parsed)
    found = kept_model(stage_dir)
    if found is None:
        raise ActuatorRefusal(f"Training stage in {stage_dir} produced no saved model artifact.")
    model_path, held = found
    if held:
        quantize.refuse_held(stage_dir, model_path, export_anyway=context.export_anyway)
    traits = compat.inspect_model_traits(model_path, allow_hub=False)
    return StageResult(
        artifact=str(model_path),
        artifact_kind=traits.artifact_kind,
        metadata={"held": bool(held)},
    )


def _default_merge_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, MergeStage)
    from actuator.actuators import quantize

    out_model = stage_dir / "model"
    current = quantize.resolve_model_source(
        context.current_artifact, export_anyway=context.export_anyway
    )
    if stage.mode == "mergekit" and context.current_kind == "peft-adapter":
        raise ActuatorRefusal(
            "`merge` with `mode: mergekit` requires 16-bit HF weights, not an unmerged LoRA "
            "adapter. Insert a `merge` stage with `mode: adapter` first, then run `mode: mergekit`.",
            code="compat_conflict",
            facts={"mode": stage.mode, "artifact_kind": context.current_kind},
        )
    if stage.mode == "adapter":
        ignored = [
            name
            for name in ("method", "weight", "config", "base_model")
            if getattr(stage, name) is not None
        ]
        if ignored:
            raise ActuatorRefusal(
                f"`merge` with `mode: adapter` does not accept mergekit option(s): "
                f"{', '.join(ignored)}. Set `mode: mergekit` or remove those options.",
                code="compat_conflict",
                facts={"mode": stage.mode, "ignored_fields": ignored},
            )
        run_dir = current.parent if (current.parent / "receipt.json").is_file() else None
        result_path = quantize.merged(run_dir, current, out_model)
        return StageResult(
            artifact=str(result_path),
            artifact_kind="hf-16bit",
            reference_16bit=str(result_path),
        )
    from actuator.doors import mergekit

    if stage.config is not None:
        if isinstance(stage.config, Mapping):
            cfg_path = stage_dir / "merge.yaml"
            cfg_path.write_text(yaml.safe_dump(dict(stage.config), sort_keys=False), encoding="utf-8")
        else:
            cfg_path = Path(stage.config)
        mergekit.merge(cfg_path, out_model)
    else:
        base = stage.base_model or context.reference_16bit
        if base is None:
            raise ActuatorRefusal("Merge stage requires `base_model` or a prior 16-bit reference.")
        mergekit.merge_onto(
            str(quantize.resolve_model_source(base, export_anyway=context.export_anyway)),
            str(current),
            out_model,
            method=stage.method or "linear",
            weight=stage.weight if stage.weight is not None else 0.5,
        )
    return StageResult(
        artifact=str(out_model),
        artifact_kind="hf-16bit",
        reference_16bit=str(out_model),
    )


def _default_surgery_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, SurgeryStage)
    if stage.method != "heretic":
        raise ActuatorRefusal(
            f"Unsupported surgery method {stage.method!r}; supported method is 'heretic'.",
            code="unsupported_stage",
            facts={"stage_kind": stage.kind, "method": stage.method},
        )
    env_overrides: dict[str, str] = {}
    for key, val in stage.params.items():
        k_str = str(key)
        if not _ENV_KEY_RE.fullmatch(k_str):
            raise ActuatorRefusal(
                f"Invalid surgery param name {k_str!r}: must be a valid identifier.",
                code="compat_conflict",
                facts={"param": k_str},
            )
        if k_str.lower() in _HERETIC_RESERVED_PARAMS:
            raise ActuatorRefusal(
                f"Surgery param {k_str!r} cannot be overridden because Actuator manages "
                "headless model/save settings automatically.",
                code="compat_conflict",
                facts={"param": k_str},
            )
        env_key = f"HERETIC_{k_str.upper()}"
        if isinstance(val, (bool, list, dict)):
            env_overrides[env_key] = json.dumps(val)
        else:
            env_overrides[env_key] = str(val)

    from actuator.actuators import quantize
    from actuator.doors import heretic

    model_path = quantize.resolve_model_source(
        context.current_artifact, export_anyway=context.export_anyway
    )
    previous_env: dict[str, str | None] = {k: os.environ.get(k) for k in env_overrides}
    try:
        os.environ.update(env_overrides)
        saved = heretic.abliterate(str(model_path), stage_dir)
    finally:
        for k, prev in previous_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
    return StageResult(
        artifact=str(saved),
        artifact_kind="hf-16bit",
        reference_16bit=str(saved),
        metadata={"method": stage.method, **({"params": dict(stage.params)} if stage.params else {})},
    )


def _default_rotate_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, RotateStage)
    if not stage.strip_quantization_config:
        raise ActuatorRefusal(
            "`rotate.strip_quantization_config: false` is not supported: offline SpinQuant "
            "rotation always writes unquantized 16-bit HF weights with `quantization_config` stripped.",
            code="compat_conflict",
            facts={"strip_quantization_config": False},
        )
    if stage.transform_type == "random-hadamard" and (
        stage.block_size == "auto"
        or (
            isinstance(stage.block_size, int)
            and stage.block_size > 0
            and (stage.block_size & (stage.block_size - 1)) == 0
        )
    ):
        raise ActuatorRefusal(
            "`rotate.transform_type: random-hadamard` is only selected by llm-compressor "
            "when `block_size` is not a power of 2. Use `transform_type: hadamard` or supply "
            "a non-power-of-2 `block_size`.",
            code="compat_conflict",
            facts={"transform_type": stage.transform_type, "block_size": stage.block_size},
        )
    from actuator.actuators import quantize

    model_path = quantize.resolve_model_source(
        context.current_artifact, export_anyway=context.export_anyway
    )
    block_size = None if stage.block_size == "auto" else int(stage.block_size)
    out_model = stage_dir / "model"
    exported = quantize.rotate(
        model_path,
        out_model,
        rotations=stage.rotations,
        block_size=block_size,
    )
    return StageResult(
        artifact=str(exported.path),
        artifact_kind="hf-16bit",
        reference_16bit=str(exported.path),
        metadata={
            "rotations": list(stage.rotations),
            "transform_type": stage.transform_type,
            "block_size": stage.block_size,
            "strip_quantization_config": stage.strip_quantization_config,
        },
    )


def _default_prune_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, PruneStage)
    from actuator.actuators import quantize

    model_path = quantize.resolve_model_source(
        context.current_artifact, export_anyway=context.export_anyway
    )
    cal_file = stage.calibration_data or context.calibration_data
    if cal_file is None and context.run_dir is not None:
        trained_rows = quantize.training_rows(context.run_dir)
        if trained_rows is not None:
            cal_file = str(trained_rows)
    out_model = stage_dir / "model"
    exported = quantize.prune(
        model_path,
        out_model,
        method=stage.method,
        keep_ratio=stage.keep_ratio,
        calibration_data=cal_file,
        calibration_samples=stage.calibration_samples,
    )
    return StageResult(
        artifact=str(exported.path),
        artifact_kind="hf-16bit",
        reference_16bit=str(exported.path),
        metadata={
            "method": stage.method,
            "keep_ratio": stage.keep_ratio,
            "calibration_samples": stage.calibration_samples,
        },
    )


def _default_export_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, ExportStage)
    from actuator.actuators import quantize

    model_path = quantize.resolve_model_source(
        context.current_artifact, export_anyway=context.export_anyway
    )
    cal_file = stage.calibration_data or context.calibration_data
    if cal_file is None and context.run_dir is not None:
        trained_rows = quantize.training_rows(context.run_dir)
        if trained_rows is not None:
            cal_file = str(trained_rows)
    eval_file = stage.eval_data or context.eval_data

    if stage.runtime == "gguf":
        types: tuple[str, ...]
        raw_quant = stage.quant
        if raw_quant is None:
            types = (quantize.GGUF_DEFAULT,)
        elif isinstance(raw_quant, str):
            types = tuple(part.strip() for part in raw_quant.split(",") if part.strip())
        else:
            types = tuple(raw_quant)
        if stage.imatrix and not stage.imatrix_path and cal_file is None:
            raise ActuatorRefusal(
                "Export stage sets imatrix: true, but no calibration_data or imatrix_path was supplied. "
                "Pass --data FILE, set calibration_data, or provide imatrix_path in the pipeline recipe.",
                code="calibration_data_missing",
            )
        ollama_names: list[str] = []
        if stage.ollama:
            ollama_types = ("dynamic",) if (stage.target_vram or stage.max_kld) else types
            ollama_names = quantize.ollama_names(stage.ollama, ollama_types)
            quantize.refuse_without_ollama()
            quantize.refuse_taken_ollama(ollama_names, replace=False)

        # When an explicit downstream eval stage owns the comparison, avoid running a redundant
        # automatic comparison inside export (while still providing eval_data when --max-kld needs it).
        defer_judge = context.has_downstream_eval
        pass_no_judge = stage.no_judge or (defer_judge and stage.max_kld is None)
        skip_final_judge = defer_judge and not pass_no_judge

        out_gguf = stage_dir / "gguf"
        written = quantize.gguf(
            model_path,
            out_gguf,
            types=types,
            converter=stage.converter,
            judge_run=None if pass_no_judge else context.run_dir,
            target_vram=stage.target_vram,
            max_kld=stage.max_kld,
            context=stage.context,
            kv_quant=str(stage.kv_quant) if stage.kv_quant is not None else None,
            kv_quant_v=str(stage.kv_quant_v) if stage.kv_quant_v is not None else None,
            cpu_moe=stage.cpu_moe,
            calibration_mode=stage.calibration_mode,
            calibration_data=(
                cal_file
                if (not stage.imatrix_path and (stage.imatrix or stage.calibration_mode != "full"))
                else None
            ),
            calibration_mix=stage.calibration_mix,
            imatrix_path=stage.imatrix_path,
            eval_data=None if pass_no_judge else eval_file,
            no_nextn=stage.no_nextn,
            mtp=stage.mtp,
            no_judge=pass_no_judge,
            skip_final_judge=skip_final_judge,
        )
        ollama_created: list[str] = []
        if stage.ollama:
            actual_names = quantize.ollama_names(stage.ollama, [kind for kind, _, _ in written])
            ollama_bin = shutil.which("ollama")
            if ollama_bin is None:
                raise ActuatorRefusal(
                    f"the GGUF files and their Modelfiles are in {out_gguf}, but Ollama is not "
                    "installed on this computer, so nothing was added to Ollama.",
                    code="ollama_missing",
                )
            taken = quantize.ollama_taken(actual_names)
            if taken is None:
                raise ActuatorRefusal(
                    f"the GGUF files and their Modelfiles are in {out_gguf}, but Ollama did not "
                    "answer `ollama list`, so nothing was added to Ollama."
                )
            if taken:
                raise ActuatorRefusal(
                    f"the GGUF files and their Modelfiles are in {out_gguf}, but Ollama already "
                    f"has model(s) named {', '.join(taken)}, so nothing was added to Ollama.",
                    code="ollama_name_taken",
                    facts={"names": taken},
                )
            for (_, _, modelfile), name in zip(written, actual_names, strict=True):
                created = subprocess.run(
                    [ollama_bin, "create", name, "-f", str(modelfile)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    check=False,
                )
                if created.returncode != 0:
                    print(created.stdout, end="", file=sys.stderr)
                    raise ActuatorRefusal(
                        f"the GGUF files and their Modelfiles are in {out_gguf}, but "
                        f"`ollama create {name}` exited {created.returncode} (its output is above)."
                    )
                ollama_created.append(name)

        artifact = str(written[0][1].path) if len(written) == 1 else str(out_gguf)
        meta: dict[str, Any] = {"runtime": "gguf", "files": [str(a.path) for _, a, _ in written]}
        if ollama_created:
            meta["ollama_models"] = ollama_created
        return StageResult(
            artifact=artifact,
            artifact_kind="gguf",
            metadata=meta,
        )

    out_model = stage_dir / "model"

    if stage.runtime == "vllm":
        exported = quantize.vllm(
            model_path,
            out_model,
            stage.scheme or "FP8_DYNAMIC",
            pre_transform=stage.pre_transform,
            algorithm=stage.algorithm,
            kv_quant=str(stage.kv_quant) if stage.kv_quant is not None else "none",
            calibration_mode=stage.calibration_mode,
            calibration_data=cal_file,
            calibration_mix=stage.calibration_mix,
        )
        return StageResult(
            artifact=str(exported.path),
            artifact_kind="compressed-tensors",
            metadata={
                "runtime": "vllm",
                "scheme": stage.scheme or "FP8_DYNAMIC",
                "pre_transform": stage.pre_transform,
                "algorithm": stage.algorithm,
            },
        )

    if stage.runtime == "mlx":
        exported = quantize.mlx(
            model_path,
            out_model,
            q_bits=stage.q_bits,
            method=stage.mlx_method,
            q_mode=stage.q_mode,
            q_group_size=stage.q_group_size,
            quant_predicate=stage.quant_predicate,
            target_bpw=stage.target_bpw,
            dwq_cache_targets=stage.dwq_cache_targets,
            calibration_data=cal_file,
            calibration_mode=stage.calibration_mode,
            calibration_mix=stage.calibration_mix,
        )
        mlx_stage_meta: dict[str, Any] = {
            "runtime": "mlx",
            "mlx_method": stage.mlx_method,
            "q_bits": stage.q_bits,
            "q_mode": stage.q_mode,
        }
        if stage.target_bpw is not None:
            mlx_stage_meta["target_bpw"] = stage.target_bpw
        if "measured_bpw" in exported.metadata:
            mlx_stage_meta["measured_bpw"] = exported.metadata["measured_bpw"]
        return StageResult(
            artifact=str(exported.path),
            artifact_kind="mlx",
            metadata=mlx_stage_meta,
        )

    exported = quantize.torchao(
        model_path,
        out_model,
        stage.scheme or "int4",
        as_trained=stage.as_trained,
    )
    return StageResult(
        artifact=str(exported.path),
        artifact_kind="torchao",
        metadata={"runtime": "torchao", "scheme": stage.scheme or "int4"},
    )


def _default_eval_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, EvalStage)
    from actuator.actuators import quantize

    against = stage.against or context.reference_16bit
    if against is None:
        raise ActuatorRefusal(
            "Evaluation stage needs a 16-bit reference model (`against` or prior 16-bit stage)."
        )
    specs = (
        tuple(p.strip() for p in stage.eval.split(",") if p.strip())
        if isinstance(stage.eval, str)
        else tuple(str(p).strip() for p in stage.eval if str(p).strip())
    )
    if not specs:
        raise ActuatorRefusal(
            "Evaluation stage must name at least one evaluation spec (for example `quantized`).",
            code="compat_conflict",
        )
    if "quantized" in specs:
        others = [spec for spec in specs if spec != "quantized"]
        if others:
            raise ActuatorRefusal(
                f"eval: quantized runs on its own and cannot be combined with "
                f"{', '.join(others)} in one stage. Split them into separate `eval` stages.",
                code="compat_conflict",
                facts={"eval": list(specs), "others": others},
            )
    is_quantized_artifact = context.current_kind in (
        "gguf",
        "compressed-tensors",
        "mlx",
        "torchao",
    )
    if is_quantized_artifact and "quantized" not in specs:
        raise ActuatorRefusal(
            f"Quantized artifact kind {context.current_kind!r} only supports `eval: quantized` "
            f"in a pipeline stage, got {', '.join(specs)}.",
            code="compat_conflict",
            facts={"artifact_kind": context.current_kind, "eval": list(specs)},
        )
    if "quantized" in specs:
        from actuator.eval.quantized import CONTEXT, judge_artifact

        q_path = quantize.resolve_model_source(
            context.current_artifact, export_anyway=context.export_anyway
        )
        ref_path = quantize.resolve_model_source(against, export_anyway=context.export_anyway)
        cpu_moe_val = stage.cpu_moe if isinstance(stage.cpu_moe, int) else None
        doc = judge_artifact(
            q_path,
            reference_path=ref_path,
            out_dir=stage_dir,
            runtime=stage.runtime,
            run_dir=context.run_dir,
            data_file=stage.data or context.eval_data,
            calibration_file=context.calibration_data,
            kv_quant=stage.kv_quant,
            context=stage.context or CONTEXT,
            cpu_moe=cpu_moe_val,
        )
        if stage.strict_gate:
            entries = doc.get("files") or ()
            failed_files = [
                str(entry.get("file") or "<artifact>")
                for entry in entries
                if isinstance(entry, Mapping)
                and isinstance(entry.get("sanity"), Mapping)
                and entry["sanity"].get("passed") is False
            ]
            if not entries or failed_files:
                why = (
                    f"reply sanity check failed for {', '.join(failed_files)}"
                    if failed_files
                    else "quantized evaluation produced no judged file entries"
                )
                raise ActuatorRefusal(
                    f"Strict gate failed on quantized evaluation: {why} "
                    f"(see {stage_dir / 'quantized.json'}).",
                    code="refused",
                    facts={
                        "strict_gate": True,
                        "failed_files": failed_files,
                        "quantized_file": str(stage_dir / "quantized.json"),
                    },
                )
        return StageResult(
            artifact=str(stage_dir),
            artifact_kind=context.current_kind,
            metadata={
                "against": against,
                "runtime": doc.get("runtime", stage.runtime),
                "quantized_file": str(stage_dir / "quantized.json"),
            },
        )
    from actuator.eval.judge import judge_model

    judge_model(
        context.current_artifact,
        against,
        evals=specs,
        data=stage.data or context.eval_data,
        out=stage_dir,
        strict_gate=stage.strict_gate,
    )
    return StageResult(
        artifact=str(stage_dir),
        artifact_kind=context.current_kind,
        metadata={"against": against, "eval": list(specs)},
    )


def _default_deferred_block_executor(
    stage: StageSpec, context: PipelineContext, stage_dir: Path
) -> StageResult:
    """Refuse stages that are not yet available in this release."""
    raise ActuatorRefusal(
        f"Pipeline stage `{stage.kind}` is not yet available in this release. "
        f"Remove the `{stage.kind}` stage or supply a custom stage executor.",
        code="unsupported_stage",
        facts={"stage_kind": stage.kind},
    )


_DEFAULT_EXECUTORS: dict[str, StageExecutor] = {
    "train": _default_train_executor,
    "merge": _default_merge_executor,
    "surgery": _default_surgery_executor,
    "rotate": _default_rotate_executor,
    "prune": _default_prune_executor,
    "export": _default_export_executor,
    "recover": _default_deferred_block_executor,
    "draft_head": _default_deferred_block_executor,
    "eval": _default_eval_executor,
}


def run_pipeline_recipe(
    recipe: PipelineRecipe | str | Path | Mapping[str, Any],
    *,
    out: str | Path,
    model_override: str | None = None,
    calibration_override: str | None = None,
    eval_override: str | None = None,
    export_anyway: bool = False,
    dry_run: bool = False,
    overwrite: bool = False,
    resume: bool = False,
    resume_from: str | Path | None = None,
    executors: Mapping[str, StageExecutor] | None = None,
    machine: Machine | None = None,
    allow_hub: bool = False,
    host_os: str | None = None,
    host_arch: str | None = None,
) -> dict[str, Any]:
    """Validate and run a linear ``PipelineRecipe`` (or return a read-only plan on ``dry_run``)."""
    loaded = load_pipeline_recipe(recipe)
    updates: dict[str, Any] = {}
    if model_override is not None:
        updates["model"] = model_override
    if calibration_override is not None:
        updates["calibration_data"] = calibration_override
    if eval_override is not None:
        updates["eval_data"] = eval_override
    effective = loaded.model_copy(update=updates) if updates else loaded
    effective._source = loaded._source
    effective._source_sha256 = loaded._source_sha256

    merged_executors: dict[str, StageExecutor] = {**_DEFAULT_EXECUTORS, **dict(executors or {})}
    available_stages = frozenset(
        kind
        for kind, fn in merged_executors.items()
        if fn is not _default_deferred_block_executor
    )
    require_data = (
        (not dry_run)
        and (executors is None)
        and (_DEFAULT_EXECUTORS["eval"] is _default_eval_executor)
        and (_DEFAULT_EXECUTORS["export"] is _default_export_executor)
        and (_DEFAULT_EXECUTORS["prune"] is _default_prune_executor)
    )

    # 1. Pre-flight compatibility validation BEFORE any disk mutation or weight download.
    report: CompatReport = compat.validate_sequence(
        effective,
        machine=machine,
        allow_hub=allow_hub,
        export_anyway=export_anyway,
        host_os=host_os,
        host_arch=host_arch,
        require_data=require_data,
        available_stages=available_stages,
    )
    report.raise_if_incompatible()

    for issue in report.issues:
        if issue.state == "degraded":
            print(
                f"  warning [{issue.block}]: {issue.message} ({issue.remedy})",
                file=sys.stderr,
            )

    initial_traits = compat.inspect_model_traits(effective.model, allow_hub=allow_hub)
    out_path = Path(out)

    # 2. Strictly read-only dry run (zero directories or files created).
    if dry_run:
        planned_stages: list[dict[str, Any]] = []
        sim_artifact = effective.model
        sim_kind: ArtifactKind = initial_traits.artifact_kind
        sim_ref: str | None = effective.model if sim_kind == "hf-16bit" else None
        for idx, stage in enumerate(effective.stages, start=1):
            stage_id = f"{idx:02d}-{stage.kind}"
            stage_dir = out_path / stage_id
            next_kind = _expected_stage_kind(stage, sim_kind)
            planned_stages.append(
                {
                    "index": idx,
                    "stage_id": stage_id,
                    "kind": stage.kind,
                    "stage_dir": str(stage_dir),
                    "input_artifact": sim_artifact,
                    "input_kind": sim_kind,
                    "reference_16bit": sim_ref,
                    "expected_output_kind": next_kind,
                    "config": stage.model_dump(mode="json", exclude_none=True),
                }
            )
            if stage.kind != "eval":
                sim_artifact = str(stage_dir)
                sim_kind = next_kind
                if next_kind == "hf-16bit":
                    sim_ref = str(stage_dir)
        return {
            "schema": PIPELINE_PLAN_SCHEMA,
            "dry_run": True,
            "name": effective.name,
            "model": effective.model,
            "calibration_data": effective.calibration_data,
            "eval_data": effective.eval_data,
            "out": str(out_path),
            "compat": report,
            "reference_16bit": sim_ref,
            "stages": planned_stages,
        }

    # 3. Live execution / resume.
    receipt_file = out_path / PIPELINE_RECEIPT_FILE
    if not resume:
        if out_path.exists():
            if not out_path.is_dir():
                raise ActuatorRefusal(
                    f"{out_path} exists and is not a directory. Choose a directory for --out."
                )
            has_entries = any(out_path.iterdir())
            if has_entries:
                if overwrite:
                    refuse_overwrite_input_overlap(out_path, effective)
                    shutil.rmtree(out_path)
                elif receipt_file.is_file():
                    raise ActuatorRefusal(
                        f"{out_path} already holds a completed pipeline receipt ({receipt_file}). "
                        "Choose a new --out directory, pass --overwrite to replace it, or run "
                        "`actuator resume <out>` to resume an interrupted pipeline."
                    )
                else:
                    raise ActuatorRefusal(
                        f"{out_path} already exists and is not empty. Choose a new --out "
                        f"directory, pass --overwrite to replace it, or run "
                        f"`actuator resume {out_path}` if it holds an interrupted pipeline."
                    )
        elif overwrite:
            refuse_overwrite_input_overlap(out_path, effective)

    resume_root = Path(resume_from) if (resume and resume_from is not None) else out_path
    saved_recipe = out_path / PIPELINE_RECIPE_FILE
    prior_recipe_file = resume_root / PIPELINE_RECIPE_FILE
    if resume and prior_recipe_file.is_file():
        prior = load_pipeline_recipe(prior_recipe_file)
        if not _models_match(prior.model, effective.model):
            raise ActuatorRefusal(
                f"Cannot resume pipeline in {resume_root}: saved {PIPELINE_RECIPE_FILE} targets "
                f"model {prior.model!r}, but resume requested model {effective.model!r}. "
                "Resume with the original model or choose a new --out directory.",
                code="compat_conflict",
                facts={"saved_model": prior.model, "requested_model": effective.model},
            )

    out_path.mkdir(parents=True, exist_ok=True)
    if not saved_recipe.is_file() or not resume:
        saved_recipe.write_text(
            yaml.safe_dump(effective.model_dump(mode="json", exclude_none=True), sort_keys=False),
            encoding="utf-8",
        )

    initial_artifact = effective.model
    initial_run_dir: Path | None = None
    model_candidate = Path(effective.model).expanduser()
    is_convert_dir = model_candidate.is_dir() and (
        (model_candidate / "convert_manifest.json").is_file()
        or (model_candidate / "gates.json").is_file()
    )
    if model_candidate.is_dir() and (
        (model_candidate / "receipt.json").is_file() or is_convert_dir
    ):
        from actuator.actuators import quantize

        if (model_candidate / "receipt.json").is_file():
            initial_run_dir = model_candidate
        found = quantize.kept_model(model_candidate)
        if found is not None:
            resolved_model, held = found
            if held or (is_convert_dir and quantize._conversion_blocked(model_candidate)):
                quantize.refuse_held(model_candidate, resolved_model, export_anyway=export_anyway)
            initial_artifact = str(resolved_model)
    elif model_candidate.is_dir():
        from actuator.actuators import quantize

        blocked = quantize.held_back_by(model_candidate)
        if blocked is not None:
            quantize.refuse_held(blocked, model_candidate, export_anyway=export_anyway)

    context = PipelineContext(
        current_artifact=initial_artifact,
        reference_16bit=initial_artifact if initial_traits.artifact_kind == "hf-16bit" else None,
        stage_outputs={},
        current_kind=initial_traits.artifact_kind,
        calibration_data=effective.calibration_data,
        eval_data=effective.eval_data,
        export_anyway=export_anyway,
        out_dir=out_path,
        run_dir=initial_run_dir,
    )

    stage_records: list[dict[str, Any]] = []
    resumed_stages: list[str] = []
    still_resuming = bool(resume)

    for idx, stage in enumerate(effective.stages, start=1):
        stage_id = f"{idx:02d}-{stage.kind}"
        stage_dir = out_path / stage_id
        stage_receipt_path = stage_dir / STAGE_RECEIPT_FILE
        downstream_eval = _has_downstream_eval(effective.stages, idx)
        context.has_downstream_eval = downstream_eval
        config_sha = _stage_config_digest(
            stage, context=context, has_downstream_eval=downstream_eval
        )

        if still_resuming:
            src_stage_dir = resume_root / stage_id
            src_receipt_path = src_stage_dir / STAGE_RECEIPT_FILE
            verified = _verify_resumable_stage(src_receipt_path, stage_id, stage.kind, config_sha)
            if verified is not None:
                art_str = _canonicalize_artifact_str(str(verified["output_artifact"]), src_stage_dir)
                if verified.get("held") and not export_anyway:
                    from actuator.actuators import quantize

                    quantize.refuse_held(
                        src_stage_dir,
                        Path(art_str),
                        export_anyway=False,
                    )
                raw_ref = verified.get("reference_16bit")
                ref_str = (
                    _canonicalize_artifact_str(str(raw_ref), src_stage_dir)
                    if isinstance(raw_ref, str) and raw_ref
                    else None
                )
                if resume_root.resolve() != out_path.resolve():
                    stage_dir.mkdir(parents=True, exist_ok=True)
                    mirrored = {**verified, "output_artifact": art_str}
                    if ref_str is not None:
                        mirrored["reference_16bit"] = ref_str
                    write_with_digest(
                        stage_receipt_path,
                        (json.dumps(mirrored, indent=2, sort_keys=True) + "\n").encode("utf-8"),
                    )
                restored = StageResult(
                    artifact=art_str,
                    artifact_kind=verified["artifact_kind"],
                    reference_16bit=ref_str,
                    metadata=dict(verified.get("metadata") or {}),
                )
                _apply_stage_to_context(
                    context, stage, stage_id, src_stage_dir, stage_receipt_path, restored
                )
                resumed_stages.append(stage_id)
                resumed_rec: dict[str, Any] = {
                    "index": idx,
                    "stage_id": stage_id,
                    "kind": stage.kind,
                    "status": "resumed",
                    "receipt_path": os.path.relpath(stage_receipt_path, out_path),
                    "receipt_sha256": digest_file(stage_receipt_path),
                    "output_artifact": restored.artifact,
                    "artifact_kind": restored.artifact_kind,
                }
                if isinstance(verified.get("quantized_sha256"), str) and verified["quantized_sha256"]:
                    resumed_rec["quantized_sha256"] = verified["quantized_sha256"]
                stage_records.append(resumed_rec)
                continue
            still_resuming = False

        if resume and stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)
        started_at = datetime.now(UTC).isoformat()
        input_artifact = context.current_artifact
        _append_phase(out_path, stage_id, stage.kind, "started")

        executor = merged_executors.get(stage.kind)
        if executor is None:
            _append_phase(out_path, stage_id, stage.kind, "failed")
            raise ActuatorRefusal(f"No executor registered for pipeline stage kind {stage.kind!r}.")

        try:
            raw_result = executor(stage, context, stage_dir)
            result = _normalize_stage_result(raw_result, stage, context)
        except Exception:
            _append_phase(out_path, stage_id, stage.kind, "failed")
            raise

        # Canonicalize local artifact and 16-bit reference paths so resumed downstream stages
        # always resolve the exact artifact regardless of working directory.
        canonical_art = _canonicalize_artifact_str(result.artifact, stage_dir)
        canonical_ref = (
            _canonicalize_artifact_str(result.reference_16bit, stage_dir)
            if result.reference_16bit is not None
            else None
        )
        result = StageResult(
            artifact=canonical_art,
            artifact_kind=result.artifact_kind,
            reference_16bit=canonical_ref,
            metadata=dict(result.metadata),
        )

        finished_at = datetime.now(UTC).isoformat()
        _apply_stage_to_context(context, stage, stage_id, stage_dir, stage_receipt_path, result)

        quantized_sha256: str | None = None
        if stage.kind == "eval":
            q_file = stage_dir / "quantized.json"
            if not q_file.is_file():
                art_candidate = Path(result.artifact)
                if art_candidate.is_dir() and (art_candidate / "quantized.json").is_file():
                    q_file = art_candidate / "quantized.json"
            if q_file.is_file():
                quantized_sha256 = digest_file(q_file)
                digest_path = q_file.with_name(f"{q_file.name}.sha256")
                if not digest_path.is_file():
                    digest_path.write_text(
                        f"{quantized_sha256.removeprefix('sha256:')}  {q_file.name}\n",
                        encoding="utf-8",
                    )

        artifact_digest = _compute_artifact_digest(result.artifact, stage_dir)
        stage_receipt_doc: dict[str, Any] = {
            "schema": STAGE_RECEIPT_SCHEMA,
            "stage_id": stage_id,
            "index": idx,
            "kind": stage.kind,
            "stage_config_sha256": config_sha,
            "input_artifact": input_artifact,
            "output_artifact": result.artifact,
            "artifact_kind": result.artifact_kind,
            "artifact_digest": artifact_digest,
            "held": bool(result.metadata.get("held", False)),
            "reference_16bit": context.reference_16bit,
            "started_at": started_at,
            "finished_at": finished_at,
            "metadata": result.metadata,
        }
        if quantized_sha256 is not None:
            stage_receipt_doc["quantized_sha256"] = quantized_sha256
        write_with_digest(
            stage_receipt_path,
            (json.dumps(stage_receipt_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
        _append_phase(out_path, stage_id, stage.kind, "done")

        completed_rec: dict[str, Any] = {
            "index": idx,
            "stage_id": stage_id,
            "kind": stage.kind,
            "status": "completed",
            "receipt_path": os.path.relpath(stage_receipt_path, out_path),
            "receipt_sha256": digest_file(stage_receipt_path),
            "output_artifact": result.artifact,
            "artifact_kind": result.artifact_kind,
        }
        if quantized_sha256 is not None:
            completed_rec["quantized_sha256"] = quantized_sha256
        stage_records.append(completed_rec)

    pipeline_receipt_doc = {
        "schema": PIPELINE_SCHEMA,
        "name": effective.name,
        "model": effective.model,
        "calibration_data": effective.calibration_data,
        "eval_data": effective.eval_data,
        "compat": report.as_dict(),
        "final_artifact": context.current_artifact,
        "final_artifact_kind": context.current_kind,
        "reference_16bit": context.reference_16bit,
        "stages": stage_records,
        "completed_at": datetime.now(UTC).isoformat(),
    }
    write_with_digest(
        receipt_file,
        (json.dumps(pipeline_receipt_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )

    return {
        "schema": PIPELINE_SCHEMA,
        "dry_run": False,
        "name": effective.name,
        "model": effective.model,
        "out": str(out_path),
        "receipt_path": str(receipt_file),
        "compat": report,
        "final_artifact": context.current_artifact,
        "final_artifact_kind": context.current_kind,
        "reference_16bit": context.reference_16bit,
        "stages": stage_records,
        "resumed_stages": resumed_stages,
    }
