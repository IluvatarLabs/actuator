"""The ``actuator data generate`` spec: which local model writes rows, from which prompts.

A config document, so it lives beside the recipe and search grammars (pydantic and
pyyaml enter through ``actuator/recipes`` only) and is validated the same way:
``extra="forbid"``, every refusal named at the key the author typed. The generator
itself is :mod:`actuator.data.generate`.

Compute is local: an Ollama server on this machine, reached over
loopback, or a ``transformers`` model loaded here. Nothing is sent anywhere else.

``actuator data generate`` may take its prompts from documents instead (``--documents``), and
keep the best of several answers by a reward (``--best-of N --reward SPEC [--pairs]``); those
are arguments of :func:`actuator.data.generate.generate`, not keys of this document.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from actuator.recipes.schema import FieldProblem, RecipeValidationError, _problems

__all__ = [
    "ColumnSpec",
    "ConceptDataSpec",
    "GenerateSpec",
    "PromptDistillSpec",
    "VarietyAxis",
    "load_concept_spec",
    "load_generate_spec",
    "load_prompt_distill_spec",
]

_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})


class GenerateSpec(BaseModel):
    """One generation: prompts answered by a local model, local CLI, or opted-in API teacher."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Literal["ollama", "transformers", "vllm", "cli", "api", "provider"] = "ollama"
    model: str = Field(default="")
    """An Ollama model name (``ollama``), a local path or ``owner/repo@revision``
    (``transformers``), or a provider model spec when ``backend`` is ``vllm``/``cli``/``api``."""
    teacher: str | None = None
    """Optional unified provider spec (``vllm://...``, ``ollama://...``, ``cli:claude``,
    ``cli:codex``, ``cli:agy``, ``openai/...``, ``anthropic/...``)."""
    endpoint: str = "http://localhost:11434"
    """Server address (``ollama`` / ``vllm`` / ``api``); loopback enforced unless ``allow_remote``
    or a remote ``teacher``/``api``/``cli`` backend is explicitly opted in."""
    allow_remote: bool = False
    """Explicit opt-in allowing non-loopback HTTP endpoints or local subscription CLIs."""
    mask_pii: bool = False
    """Redact detected secrets and PII before sending prompts to a teacher or judge."""
    system_prompt: str | None = None
    """Optional system prompt (inline text or ``@FILE``) sent to the teacher."""
    prompts_file: str | None = None
    """Optional prompt list file (JSONL, JSON, CSV, or plain text)."""
    prompts: tuple[str | dict[str, Any], ...] = ()
    """What the model is asked: each a prompt, or a row holding a ``prompt`` and the columns a
    reward reads (``answer``, ``solution``; ``--best-of`` grades by them). Empty when prompts
    come from ``--documents`` or ``--prompts``."""
    samples: int = Field(default=1, ge=1)
    """Completions per prompt, each with its own seed (``seed + sample``)."""
    seed: int = 0
    max_new_tokens: int = Field(default=1024, gt=0)
    """The longest completion, in tokens."""

    @field_validator("prompts")
    @classmethod
    def _rows_have_a_prompt(cls, value: tuple[Any, ...]) -> tuple[Any, ...]:
        unasked = [
            index
            for index, entry in enumerate(value)
            if isinstance(entry, dict) and not isinstance(entry.get("prompt"), str)
        ]
        if unasked:
            raise ValueError(f"prompts{unasked} are rows with no text 'prompt' to ask")
        return value

    @model_validator(mode="after")
    def _validate_backend_and_endpoint(self) -> GenerateSpec:
        if not self.model.strip() and not (self.teacher and self.teacher.strip()):
            raise ValueError("either 'model' or 'teacher' must be a non-empty string")
        is_remote_opted = (
            self.allow_remote
            or self.backend in ("cli", "api", "provider")
            or bool(self.teacher and self.teacher.strip())
        )
        if not is_remote_opted and urlsplit(self.endpoint).hostname not in _LOOPBACK:
            raise ValueError(
                f"{self.endpoint!r} is not this machine; local generation uses loopback "
                f"(localhost, 127.0.0.1 or ::1). Pass allow_remote: true or --teacher SPEC "
                f"to opt into a remote endpoint."
            )
        return self


def _load_yaml_mapping(path: str | Path) -> tuple[str, Mapping[str, Any]]:
    """Read a YAML file and ensure its top-level value is a mapping."""
    source = str(path)
    try:
        document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        detail = str(exc).replace("\n", " ")
        raise RecipeValidationError(
            source, (FieldProblem(path="<file>", message=f"cannot be read: {detail}"),)
        ) from None
    if not isinstance(document, Mapping):
        raise RecipeValidationError(
            source, (FieldProblem(path="<document>", message="is not a YAML mapping"),)
        )
    return source, document


def load_generate_spec(path: str | Path) -> GenerateSpec:
    """Read and validate a YAML generation spec; refuse with every problem named."""
    source, document = _load_yaml_mapping(path)
    try:
        return GenerateSpec(**document)
    except ValidationError as exc:
        raise RecipeValidationError(source, _problems(exc)) from None


def _require_non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"'{field_name}' must be a non-empty string")
    return cleaned


class VarietyAxis(BaseModel):
    """One sampling dimension for concept-to-dataset generation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    values: tuple[str, ...] = Field(min_length=1)
    weights: tuple[float, ...] | None = None

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _require_non_empty(value, "name")

    @field_validator("values")
    @classmethod
    def _validate_values(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(item.strip() for item in value)
        if any(not item for item in cleaned):
            raise ValueError("every entry in 'values' must be a non-empty string")
        return cleaned

    @model_validator(mode="after")
    def _validate_weights(self) -> VarietyAxis:
        if self.weights is not None:
            if len(self.weights) != len(self.values):
                raise ValueError(
                    f"'weights' length ({len(self.weights)}) must match 'values' length "
                    f"({len(self.values)})"
                )
            if any((not math.isfinite(w)) or w < 0.0 for w in self.weights):
                raise ValueError("every weight must be a finite number >= 0")
            if sum(self.weights) <= 0.0:
                raise ValueError("'weights' must sum to a positive number")
        return self


class ColumnSpec(BaseModel):
    """One declarative generation or verification column in a concept dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    kind: Literal["prompt", "completion", "judge", "code_check"]
    template: str = Field(min_length=1)
    provider: str | None = None
    rubric: str | None = None
    required: bool = True
    verbalized_sampling: bool = False
    verbalized_k: int = Field(default=4, ge=2, le=8)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _require_non_empty(value, "name")

    @field_validator("template")
    @classmethod
    def _validate_template(cls, value: str) -> str:
        return _require_non_empty(value, "template")

    @field_validator("provider")
    @classmethod
    def _validate_provider(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty(value, "provider")


class ConceptDataSpec(BaseModel):
    """Declarative concept-to-dataset specification (axes, columns, held-out & RL checks)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    concept: str = Field(min_length=1)
    method: Literal["sft", "dpo", "grpo", "kto"] = "sft"
    provider: str = "ollama/qwen3:8b"
    count: int = Field(default=100, ge=1)
    heldout_count: int = Field(default=20, ge=0)
    seed: int = 42
    system_prompt: str | None = None
    axes: tuple[VarietyAxis, ...] = ()
    columns: tuple[ColumnSpec, ...] = ()
    verifier: str | None = None
    mask_pii: bool = False

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _require_non_empty(value, "name")

    @field_validator("concept")
    @classmethod
    def _validate_concept(cls, value: str) -> str:
        return _require_non_empty(value, "concept")

    @field_validator("provider")
    @classmethod
    def _validate_provider(cls, value: str) -> str:
        return _require_non_empty(value, "provider")

    @field_validator("verifier")
    @classmethod
    def _validate_verifier(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty(value, "verifier")

    @model_validator(mode="after")
    def _validate_unique_names(self) -> ConceptDataSpec:
        seen_axes: set[str] = set()
        for axis in self.axes:
            if axis.name in seen_axes:
                raise ValueError(f"duplicate variety axis name {axis.name!r}")
            seen_axes.add(axis.name)
        seen_cols: set[str] = set()
        for col in self.columns:
            if col.name in seen_cols:
                raise ValueError(f"duplicate column name {col.name!r}")
            seen_cols.add(col.name)
        return self


class PromptDistillSpec(BaseModel):
    """Specification for distilling a system prompt into model weights."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    system_prompt: str = Field(min_length=1)
    prompts_file: str = Field(min_length=1)
    teacher: str = "ollama/qwen3:8b"
    student_model: str = "Qwen/Qwen3-4B"
    max_samples: int | None = Field(default=None, ge=1)
    judge: str | None = None
    rubric: str | None = None
    seed: int = 42
    mask_pii: bool = False

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _require_non_empty(value, "name")

    @field_validator("system_prompt")
    @classmethod
    def _validate_system_prompt(cls, value: str) -> str:
        return _require_non_empty(value, "system_prompt")

    @field_validator("prompts_file")
    @classmethod
    def _validate_prompts_file(cls, value: str) -> str:
        return _require_non_empty(value, "prompts_file")

    @field_validator("teacher")
    @classmethod
    def _validate_teacher(cls, value: str) -> str:
        return _require_non_empty(value, "teacher")

    @field_validator("student_model")
    @classmethod
    def _validate_student_model(cls, value: str) -> str:
        return _require_non_empty(value, "student_model")

    @field_validator("judge")
    @classmethod
    def _validate_judge(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty(value, "judge")


def load_concept_spec(path: str | Path) -> ConceptDataSpec:
    """Read and validate a YAML concept-to-dataset spec; refuse with every problem named."""
    source, document = _load_yaml_mapping(path)
    payload: Mapping[str, Any] = document
    if set(document.keys()) == {"data"} and isinstance(document["data"], Mapping):
        payload = document["data"]
    try:
        return ConceptDataSpec(**payload)
    except ValidationError as exc:
        raise RecipeValidationError(source, _problems(exc)) from None


def load_prompt_distill_spec(path: str | Path) -> PromptDistillSpec:
    """Read and validate a YAML prompt-distillation spec; refuse with every problem named."""
    source, document = _load_yaml_mapping(path)
    try:
        return PromptDistillSpec(**document)
    except ValidationError as exc:
        raise RecipeValidationError(source, _problems(exc)) from None
