"""``actuator data generate`` and ``actuator data filter``: local/teacher data generation & filtering."""

from __future__ import annotations

from actuator.data.generate.backends import (
    DEFAULT_VLLM_URL,
    OLLAMA_TIMEOUT_SECONDS,
    VLLM_TIMEOUT_SECONDS,
    _as_finite_score as _as_finite_score,
    _best as _best,
    _combine_scores as _combine_scores,
    _grade as _grade,
    _grade_env as _grade_env,
    _hf_batched_generate as _hf_batched_generate,
    _hf_batched_generate_with_meta as _hf_batched_generate_with_meta,
    _ollama as _ollama,
    _row as _row,
    _transformers as _transformers,
    _vllm_batched_generate as _vllm_batched_generate,
    _vllm_batched_generate_with_meta as _vllm_batched_generate_with_meta,
    _vllm_endpoint as _vllm_endpoint,
)
from actuator.data.generate.documents_gen import (
    CHUNK_CHARACTERS,
    DOCUMENT_TOKENS,
    GENERATION_SCHEMA,
    GROUNDING_PROMPT,
    PAIRS_PER_DOCUMENT,
    QUESTIONS,
    _asks as _asks,
    _asks_with_meta as _asks_with_meta,
    _compute_document_coverage as _compute_document_coverage,
    _parse_grounding_verdict as _parse_grounding_verdict,
    _pieces as _pieces,
    _questions as _questions,
    _strip_thinking as _strip_thinking,
    generate,
)
from actuator.data.generate.filtering import (
    FILTER_SCHEMA,
    FILTER_TOKENS,
    _filter_from_spec as _filter_from_spec,
    _filter_grade_cache_key as _filter_grade_cache_key,
    _load_filter_jsonl_cache as _load_filter_jsonl_cache,
    _validate_pass_band as _validate_pass_band,
    filter_by_pass_rate,
    filter_prompts,
    filter_record,
)
from actuator.data.generate.teacher import (
    TEACHER_GENERATION_SCHEMA,
    _find_contaminated_indices as _find_contaminated_indices,
    _resolve_teacher_base_url as _resolve_teacher_base_url,
    _resolve_teacher_spec as _resolve_teacher_spec,
    _write as _write,
    generate_teacher_dataset,
    load_prompt_rows,
)

__all__ = [
    "CHUNK_CHARACTERS",
    "DEFAULT_VLLM_URL",
    "DOCUMENT_TOKENS",
    "FILTER_SCHEMA",
    "FILTER_TOKENS",
    "GENERATION_SCHEMA",
    "GROUNDING_PROMPT",
    "OLLAMA_TIMEOUT_SECONDS",
    "PAIRS_PER_DOCUMENT",
    "QUESTIONS",
    "TEACHER_GENERATION_SCHEMA",
    "VLLM_TIMEOUT_SECONDS",
    "filter_by_pass_rate",
    "filter_prompts",
    "filter_record",
    "generate",
    "generate_teacher_dataset",
    "load_prompt_rows",
]
