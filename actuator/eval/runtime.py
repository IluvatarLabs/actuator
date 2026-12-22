"""Evaluation runtime profile (``RuntimeProfile``) and default batch size (stdlib only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_BATCH_SIZE = 8


@dataclass(frozen=True)
class RuntimeProfile:
    """Evaluation measurement configuration (full profile or batch/samples/vllm/kv_cache override)."""

    engine_version: str | None = None
    device: str | None = None
    dtype: str | None = None
    max_new_tokens: int | None = None
    apply_chat_template: bool = True
    seed: int = 0
    warmup_requests: int = 0
    grammar_schemas: dict[str, dict[str, Any]] = field(default_factory=dict)
    batch_size: int | None = None
    samples: int = 1
    vllm: bool = False
    kv_cache: str | None = None

    def __post_init__(self) -> None:
        if type(self.samples) is not int or self.samples <= 0:
            raise ValueError("samples must be a positive integer")
        if type(self.vllm) is not bool:
            raise ValueError("vllm must be true or false")
        if self.kv_cache is not None and self.kv_cache not in ("int4", "int3"):
            raise ValueError(f"kv_cache must be 'int4', 'int3', or None, got {self.kv_cache!r}")
        if self.batch_only:
            more = (
                (self.device, self.dtype, self.max_new_tokens) != (None, None, None)
                or (self.apply_chat_template, self.seed, self.warmup_requests) != (True, 0, 0)
                or bool(self.grammar_schemas)
            )
            if (
                self.batch_size is None
                and self.samples == 1
                and not self.vllm
                and self.kv_cache is None
            ) or more:
                raise ValueError(
                    "evaluation: give batch_size, samples or vllm alone (the run's own "
                    "measurement, changed only there), or a whole profile with engine_version, "
                    "device, dtype and max_new_tokens"
                )
            if self.batch_size is not None and (
                type(self.batch_size) is not int or self.batch_size <= 0
            ):
                raise ValueError("batch_size must be a positive integer")
            return
        if not isinstance(self.engine_version, str) or not self.engine_version.strip():
            raise ValueError("runtime engine_version must be explicit")
        if not isinstance(self.device, str) or self.device not in {"cpu", "mps", "cuda"}:
            raise ValueError("runtime device must be cpu, mps, or cuda")
        if not isinstance(self.dtype, str) or self.dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("unsupported runtime dtype")
        if type(self.max_new_tokens) is not int or self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        if type(self.warmup_requests) is not int or self.warmup_requests < 0:
            raise ValueError("warmup_requests must be a nonnegative integer")
        if type(self.seed) is not int or type(self.apply_chat_template) is not bool:
            raise ValueError("seed and apply_chat_template must be an integer and boolean")
        if not isinstance(self.grammar_schemas, dict) or any(
            not isinstance(k, str) or not k.strip() or not isinstance(v, dict)
            for k, v in self.grammar_schemas.items()
        ):
            raise ValueError("grammar_schemas must map pack names to JSON schema objects")
        if self.batch_size is not None and (
            type(self.batch_size) is not int or self.batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer")

    @property
    def batch(self) -> int:
        return self.batch_size or DEFAULT_BATCH_SIZE

    @property
    def batch_only(self) -> bool:
        return self.engine_version is None
