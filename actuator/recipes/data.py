"""Validated specs for ``actuator data generate``, concept datasets, and prompt distillation."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from actuator.net.ssrf import is_loopback_host
from actuator.recipes.schema import load_spec
from actuator.recipes.schema.fields import Amount, Count, Int, Section, Text, Whole


class GenerateSpec(Section):
    backend: Literal["ollama", "transformers", "vllm", "cli", "api", "provider"] = "ollama"
    model: str = ""
    teacher: str | None = None
    endpoint: str = "http://localhost:11434"
    allow_remote: bool = False
    mask_pii: bool = False
    system_prompt: str | None = None
    prompts_file: str | None = None
    prompts: tuple[str | dict[str, Any], ...] = ()
    samples: Count = 1
    seed: Int = 0
    max_new_tokens: Count = 1024

    @field_validator("prompts")
    @classmethod
    def _rows_have_prompt(cls, value: tuple[Any, ...]) -> tuple[Any, ...]:
        rows = {at: row for at, row in enumerate(value) if isinstance(row, dict)}
        bad = [at for at, row in rows.items() if not isinstance(row.get("prompt"), str)]
        if bad:
            raise ValueError(f"prompts{bad} are rows with no text 'prompt'")
        return value

    @model_validator(mode="after")
    def _writer_and_place(self) -> GenerateSpec:
        taught = bool(self.teacher and self.teacher.strip())
        if not self.model.strip() and not taught:
            raise ValueError("either 'model' or 'teacher' must be a non-empty string")
        remote = self.allow_remote or taught or self.backend in ("cli", "api", "provider")
        host = urlsplit(self.endpoint).hostname or ""
        if not remote and not is_loopback_host(host, strict=True):
            raise ValueError(
                f"{self.endpoint!r} must be loopback unless allow_remote or --teacher is set"
            )
        return self


class VarietyAxis(Section):
    name: Text
    values: tuple[Text, ...] = Field(min_length=1)
    weights: tuple[Amount, ...] | None = None

    @model_validator(mode="after")
    def _one_weight_each(self) -> VarietyAxis:
        if self.weights is not None:
            if len(self.weights) != len(self.values):
                raise ValueError(
                    f"'weights' length ({len(self.weights)}) != 'values' ({len(self.values)})"
                )
            if sum(self.weights) <= 0:
                raise ValueError("'weights' must have a positive sum")
        return self


class ColumnSpec(Section):
    name: Text
    kind: Literal["prompt", "completion", "judge", "code_check"]
    template: Text
    provider: Text | None = None
    rubric: str | None = None
    required: bool = True
    verbalized_sampling: bool = False
    verbalized_k: int = Field(default=4, ge=2, le=8)


class ConceptDataSpec(Section):
    name: Text
    concept: Text
    method: Literal["sft", "dpo", "grpo", "kto"] = "sft"
    provider: Text = "ollama/qwen3:8b"
    count: Count = 100
    heldout_count: Whole = 20
    seed: Int = 42
    system_prompt: str | None = None
    axes: tuple[VarietyAxis, ...] = ()
    columns: tuple[ColumnSpec, ...] = ()
    verifier: Text | None = None
    mask_pii: bool = False

    @model_validator(mode="after")
    def _unique_names(self) -> ConceptDataSpec:
        for label, items in (("variety axis", self.axes), ("column", self.columns)):
            for name, uses in Counter(item.name for item in items).items():
                if uses > 1:
                    raise ValueError(f"duplicate {label} name {name!r}")
        return self


class PromptDistillSpec(Section):
    name: Text
    system_prompt: Text
    prompts_file: Text
    teacher: Text = "ollama/qwen3:8b"
    student_model: Text = "Qwen/Qwen3-4B"
    max_samples: Count | None = None
    judge: Text | None = None
    rubric: str | None = None
    seed: Int = 42
    mask_pii: bool = False


def load_generate_spec(path: str | Path) -> GenerateSpec:
    return load_spec(path, GenerateSpec)


def load_concept_spec(path: str | Path) -> ConceptDataSpec:
    return load_spec(path, ConceptDataSpec, inside="data")
