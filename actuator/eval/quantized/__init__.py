"""Judging a quantized model beside its 16-bit reference, on the runtime that will serve it."""

from __future__ import annotations

from actuator.eval.quantized import _backend_gguf as _backend_gguf
from actuator.eval.quantized._backend_gguf import judge_lora_gguf as judge_lora_gguf
from actuator.eval.quantized._metrics import (
    compute_rollout_divergence as compute_rollout_divergence,
    evaluate_quantized_strict_verdict as evaluate_quantized_strict_verdict,
    evaluate_rollout_sanity as evaluate_rollout_sanity,
    resolve_agent_envs as resolve_agent_envs,
)
from actuator.eval.quantized._metrics_needles import (
    resolve_long_context_lengths as resolve_long_context_lengths,
)
from actuator.eval.quantized._request import (
    CONTEXT as CONTEXT,
    MAX_KLD_CONTEXT as MAX_KLD_CONTEXT,
    EvalRequest as EvalRequest,
)
from actuator.eval.quantized._runner import (
    detect_runtime as detect_runtime,
    judge_artifact as judge_artifact,
    judge_export as judge_export,
    judge_quantized as judge_quantized,
)
from actuator.runtime.llama_server import (
    resolve_complete_gguf_shards as resolve_complete_gguf_shards,
)
