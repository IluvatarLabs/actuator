"""How a model is measured: :class:`RuntimeProfile`, the recipe's ``evaluation:`` section, and
the batch size a measurement takes when none is declared. Stdlib only; no inference engine lives
here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_BATCH_SIZE = 8
"""Prompts generated (or rows scored) together when ``evaluation.batch_size`` is undeclared:
transformers' own evaluation default (``TrainingArguments.per_device_eval_batch_size = 8``,
``training_args.py:1096``). A model the gate's measurement places partly in this computer's
memory is measured one at a time instead, lm-eval's Transformers default
(``adapters.trl.measure``). Lower it when a measurement runs out of memory."""


@dataclass(frozen=True)
class RuntimeProfile:
    """How a model is measured. A full profile names ``engine_version``, ``device``,
    ``dtype`` and ``max_new_tokens``. ``evaluation: {batch_size: N}`` alone is a profile too
    (:attr:`batch_only`): the run measures exactly as it does with no profile (its own
    numerics and generation, ``appliance.run_profile``) at that batch size, so the one knob
    a measurement that runs out of memory needs is reachable without the rest.
    :attr:`samples` and :attr:`vllm` are admitted beside it the same way: each changes how
    one measurement is taken, not the run's numerics."""

    engine_version: str | None = None
    device: str | None = None
    dtype: str | None = None
    max_new_tokens: int | None = None
    apply_chat_template: bool = True
    seed: int = 0
    warmup_requests: int = 0
    # Per-pack constraints: extraction grammar must not constrain retained math tasks.
    grammar_schemas: dict[str, dict[str, Any]] = field(default_factory=dict)
    batch_size: int | None = None
    """``evaluation.batch_size``: prompts per greedy batch, left-padded (``None``:
    :data:`DEFAULT_BATCH_SIZE`, or one at a time for a model placed partly in this computer's
    memory). Batched completions can differ from one-at-a-time ones in the last bits, so the
    reference cache is keyed on it and both ends of the gate use the untouched model's."""
    samples: int = 1
    """``evaluation.samples``: answers per prompt on the held-out ``reward`` check (GRPO's
    rows). 1, the default, is one greedy answer. Above 1, each prompt is answered
    that many times with GRPO's own sampling (temperature 1.0, top_p 1.0, no top-k), each row's
    value is its mean reward (``avg@k``), and ``pass@k`` is reported when every reward is binary
    (0 or 1). Read by that check only."""
    vllm: bool = False
    """``evaluation.vllm``: run the ``lm-eval:<task>`` checks through lm-eval's vLLM backend
    (``lm_eval/models/vllm_causallms.py``, 0.4.13) rather than its transformers one, on Linux
    with an NVIDIA GPU and vLLM installed. Off by default. Both models of the gate are
    measured the same way (the reference cache is keyed on the whole profile)."""
    kv_cache: str | None = None
    """Optional compressed KV cache mode (``"int4"`` or ``"int3"``) for local Transformers
    evaluation generation (``actuator eval --kv-cache int4|int3``)."""

    def __post_init__(self) -> None:
        if type(self.samples) is not int or self.samples <= 0:
            raise ValueError("samples must be a positive integer")
        if type(self.vllm) is not bool:
            raise ValueError("vllm must be true or false")
        if self.kv_cache is not None and self.kv_cache not in ("int4", "int3"):
            raise ValueError(f"kv_cache must be 'int4', 'int3', or None, got {self.kv_cache!r}")
        if self.batch_only:
            more = (self.device, self.dtype, self.max_new_tokens) != (None, None, None) or (
                (self.apply_chat_template, self.seed, self.warmup_requests) != (True, 0, 0)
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
        if (not isinstance(self.grammar_schemas, dict) or
                any(not isinstance(k, str) or not k.strip() or not isinstance(v, dict)
                    for k, v in self.grammar_schemas.items())):
            raise ValueError("grammar_schemas must map pack names to JSON schema objects")
        if self.batch_size is not None and (type(self.batch_size) is not int or self.batch_size <= 0):
            raise ValueError("batch_size must be a positive integer")

    @property
    def batch(self) -> int:
        """The batch size in force: the declared one, else :data:`DEFAULT_BATCH_SIZE`."""
        return self.batch_size or DEFAULT_BATCH_SIZE

    @property
    def batch_only(self) -> bool:
        """Whether only ``batch_size``, ``samples`` or ``vllm`` was declared
        (``engine_version`` absent): the run's own measurement changed only there, never a
        profile of its own numerics."""
        return self.engine_version is None
