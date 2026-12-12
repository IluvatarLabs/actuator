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

__all__ = ["GenerateSpec", "load_generate_spec"]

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


def load_generate_spec(path: str | Path) -> GenerateSpec:
    """Read and validate a YAML generation spec; refuse with every problem named."""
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
    try:
        return GenerateSpec(**document)
    except ValidationError as exc:
        raise RecipeValidationError(source, _problems(exc)) from None
