"""Opt-in ``tokenizer-bench`` RL environment for ``cpu_c11`` C11/SIMD tokenizer kernels.

Strictly separate from :mod:`actuator.probes.envs.kernel_bench`'s 15 GPU/MLX
operator families so GPU benchmarks and rewards remain 100% untouched.

Covers 2 tokenizer kernel families:
1. ``tokenizer_encode``     — bit-exact batch UTF-8 -> int32 token-ID encoding
2. ``tokenizer_batch_pack`` — high-throughput multi-thread batch tokenization for packing

Zero top-level ``torch``, ``triton``, or ``mlx`` imports (pure stdlib).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.stats import (
    ALPHA,
    continuous_paired_test,
    paired_verdict_statistics,
)
from actuator.kernels.cpu_c11 import (
    DEFAULT_DOCKER_CPU_IMAGE,
    ISOLATION_DOCKER_CPU,
    verify_cpu_c11_candidate,
)
from actuator.kernels.tokenizer_spec import export_atok
from actuator.kernels.verifier import VerificationReceipt
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    extract_fenced_block,
    strip_think_block,
    task_row,
)

__all__ = [
    "TOKENIZER_BENCH_FAMILIES",
    "TokenizerBenchEnvironment",
    "TokenizerBenchGrade",
    "TokenizerTaskSpec",
    "build_tokenizer_bench_catalog",
    "summarize_tokenizer_bench",
]

TOKENIZER_BENCH_FAMILIES: tuple[str, ...] = (
    "tokenizer_encode",
    "tokenizer_batch_pack",
)

_SYSTEM_PROMPT_C11 = (
    "You are a systems performance engineer targeting the `cpu_c11` tokenizer backend. "
    "Write a self-contained C11 + SIMD source file inside a single fenced ```c block "
    "implementing `const int32_t ACTUATOR_REPLACED_COUNT = 1;`, `atok_init`, `atok_free`, "
    "and `atok_encode_batch` matching the canonical `.atok` v1 format with 100% bit-exact "
    "int32 token-ID parity across all 1,112,064 Unicode scalar values, zero ASan/UBSan/TSan "
    "errors, and strict compliance with Actuator's C11 header allowlist."
)

_FAMILY_PROFILES: dict[str, tuple[dict[str, Any], ...]] = {
    "tokenizer_encode": (
        {
            "label": "bpe_byte_level_1t",
            "model_kind": "bpe_byte_level",
            "num_threads": 1,
            "description": "Single-thread bit-exact ByteLevel BPE encoding (Qwen3/Llama-3/gpt-oss class).",
        },
        {
            "label": "bpe_metaspace_1t",
            "model_kind": "bpe_metaspace",
            "num_threads": 1,
            "description": "Single-thread bit-exact Metaspace BPE encoding with O(N log N) merges (Gemma 4 class).",
        },
        {
            "label": "unigram_viterbi_1t",
            "model_kind": "unigram",
            "num_threads": 1,
            "description": "Single-thread bit-exact SentencePiece Unigram Viterbi DP encoding (T5/BGE class).",
        },
    ),
    "tokenizer_batch_pack": (
        {
            "label": "bpe_byte_level_4t",
            "model_kind": "bpe_byte_level",
            "num_threads": 4,
            "description": "4-thread TSan-clean ByteLevel BPE batch encoding for SFT/RL packing.",
        },
        {
            "label": "bpe_metaspace_4t",
            "model_kind": "bpe_metaspace",
            "num_threads": 4,
            "description": "4-thread TSan-clean Metaspace BPE batch encoding for long-context chunking.",
        },
        {
            "label": "unigram_viterbi_4t",
            "model_kind": "unigram",
            "num_threads": 4,
            "description": "4-thread TSan-clean Unigram Viterbi batch encoding for multi-doc batches.",
        },
    ),
}


@dataclass(frozen=True)
class TokenizerTaskSpec:
    """Deterministic specification for one ``env:tokenizer-bench`` task."""

    task_id: str
    op_family: str
    profile_label: str
    model_kind: str
    num_threads: int
    description: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "op_family": self.op_family,
            "profile_label": self.profile_label,
            "model_kind": self.model_kind,
            "num_threads": self.num_threads,
            "description": self.description,
        }


@dataclass(frozen=True)
class TokenizerBenchGrade:
    """Decoupled evaluation outcome for one ``env:tokenizer-bench`` task."""

    task_id: str
    op_family: str
    compiled: bool
    parity_passed: bool
    speedup: float | None
    candidate_us: float | None
    baseline_us: float | None
    reward: float
    error_class: str = ""
    receipt: VerificationReceipt | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "op_family": self.op_family,
            "compiled": self.compiled,
            "parity_passed": self.parity_passed,
            "speedup": self.speedup,
            "candidate_us": self.candidate_us,
            "baseline_us": self.baseline_us,
            "reward": round(self.reward, 6),
            "error_class": self.error_class,
            "receipt": self.receipt.as_dict() if self.receipt else None,
        }


def build_tokenizer_bench_catalog(
    families: Sequence[str] | None = None,
) -> list[TokenizerTaskSpec]:
    """Deterministically build the opt-in ``tokenizer-bench`` catalog (2 families)."""
    chosen = tuple(families) if families is not None else TOKENIZER_BENCH_FAMILIES
    catalog: list[TokenizerTaskSpec] = []
    for fam in chosen:
        if fam not in _FAMILY_PROFILES:
            raise ValueError(
                f"Unknown tokenizer-bench family {fam!r}; expected one of {TOKENIZER_BENCH_FAMILIES}"
            )
        for idx, prof in enumerate(_FAMILY_PROFILES[fam]):
            catalog.append(
                TokenizerTaskSpec(
                    task_id=f"tokbench-{fam}-{idx}",
                    op_family=fam,
                    profile_label=str(prof["label"]),
                    model_kind=str(prof["model_kind"]),
                    num_threads=int(prof["num_threads"]),
                    description=str(prof["description"]),
                )
            )
    return catalog


def _geomean(values: Sequence[float]) -> float | None:
    positives = [float(v) for v in values if math.isfinite(float(v)) and float(v) > 0.0]
    if not positives:
        return None
    return math.exp(math.fsum(math.log(v) for v in positives) / len(positives))


def _metrics_for_grades(grades: Sequence[TokenizerBenchGrade]) -> dict[str, Any]:
    total = len(grades)
    if total == 0:
        return {
            "count": 0,
            "compile_rate": 0.0,
            "parity_rate": 0.0,
            "fast_p_1_2x": 0.0,
            "fast_p_1_5x": 0.0,
            "fast_p_2_0x": 0.0,
            "geomean_speedup": None,
        }
    compiled = sum(1 for g in grades if g.compiled)
    parity = sum(1 for g in grades if g.parity_passed)
    fast_1_2 = sum(1 for g in grades if g.parity_passed and g.speedup is not None and g.speedup >= 1.2)
    fast_1_5 = sum(1 for g in grades if g.parity_passed and g.speedup is not None and g.speedup >= 1.5)
    fast_2_0 = sum(1 for g in grades if g.parity_passed and g.speedup is not None and g.speedup >= 2.0)
    verified_speedups = [
        float(g.speedup) for g in grades if g.parity_passed and g.speedup is not None and g.speedup > 0.0
    ]
    gm = _geomean(verified_speedups)
    return {
        "count": total,
        "compile_rate": round(compiled / total, 6),
        "parity_rate": round(parity / total, 6),
        "fast_p_1_2x": round(fast_1_2 / total, 6),
        "fast_p_1_5x": round(fast_1_5 / total, 6),
        "fast_p_2_0x": round(fast_2_0 / total, 6),
        "geomean_speedup": round(gm, 6) if gm is not None else None,
    }


def summarize_tokenizer_bench(
    grades: Sequence[TokenizerBenchGrade],
    *,
    baseline_parity: Sequence[int | bool] | None = None,
    baseline_speedups: Sequence[float] | None = None,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Compute strictly decoupled tokenizer-bench metrics and paired stats."""
    overall = _metrics_for_grades(grades)
    by_family: dict[str, list[TokenizerBenchGrade]] = {}
    for g in grades:
        by_family.setdefault(g.op_family, []).append(g)

    per_family = {fam: _metrics_for_grades(by_family[fam]) for fam in sorted(by_family)}

    paired_stats: dict[str, Any] = {}
    if baseline_parity is not None and len(baseline_parity) == len(grades) and grades:
        cand_parity = [1 if g.parity_passed else 0 for g in grades]
        paired_stats["parity"] = paired_verdict_statistics(
            [1 if x else 0 for x in baseline_parity],
            cand_parity,
            alpha=alpha,
        )
    if baseline_speedups is not None and len(baseline_speedups) == len(grades) and grades:
        cand_sp = [
            float(g.speedup) if (g.parity_passed and g.speedup is not None) else 0.0
            for g in grades
        ]
        paired_stats["speedup"] = continuous_paired_test(
            [float(x) for x in baseline_speedups],
            cand_sp,
            higher_is_better=True,
            alpha=alpha,
        )

    return {
        "total_tasks": overall["count"],
        "compile_rate": overall["compile_rate"],
        "parity_rate": overall["parity_rate"],
        "fast_p_1_2x": overall["fast_p_1_2x"],
        "fast_p_1_5x": overall["fast_p_1_5x"],
        "fast_p_2_0x": overall["fast_p_2_0x"],
        "geomean_speedup": overall["geomean_speedup"],
        "per_family": per_family,
        "paired_stats": paired_stats or None,
    }


class TokenizerBenchEnvironment(RolloutEnvironment):
    """Opt-in C11/SIMD tokenizer kernel benchmark environment (``env:tokenizer-bench``)."""

    name = "tokenizer-bench"
    title = "C11/SIMD Tokenizer Kernel Benchmark (2 Families)"
    description = (
        "Bit-exact C11/SIMD tokenizer kernel tasks (`tokenizer_encode`, `tokenizer_batch_pack`) "
        "graded strictly in Linux `docker_cpu` with ASan/UBSan/TSan and all-1,112,064-codepoint parity."
    )
    multi_turn = False
    max_turns = 1

    def __init__(
        self,
        *,
        families: Sequence[str] | None = None,
        tokenizer_or_path: Any = None,
        isolation: str = ISOLATION_DOCKER_CPU,
        docker_image: str = DEFAULT_DOCKER_CPU_IMAGE,
    ) -> None:
        if str(isolation or "").strip().lower() in ("docker_gpu", "docker"):
            raise ValueError(
                "isolation='docker_gpu' is incompatible with cpu_c11 TokenizerBenchEnvironment; "
                "use isolation='docker_cpu'."
            )
        self._families = tuple(families) if families is not None else TOKENIZER_BENCH_FAMILIES
        self._catalog = build_tokenizer_bench_catalog(self._families)
        self._spec_by_id = {spec.task_id: spec for spec in self._catalog}
        self._tokenizer_or_path = tokenizer_or_path
        self._isolation = isolation
        self._docker_image = docker_image

    @property
    def catalog(self) -> list[TokenizerTaskSpec]:
        return list(self._catalog)

    def tasks(self) -> list[EnvironmentTask]:
        out: list[EnvironmentTask] = []
        for spec in self._catalog:
            meta = spec.as_dict()
            meta["backend"] = "cpu_c11"
            meta["isolation"] = self._isolation
            prompt = (
                f"Optimize C11/SIMD tokenizer kernel for family `{spec.op_family}` "
                f"(task `{spec.task_id}`, profile `{spec.profile_label}`, model kind `{spec.model_kind}`, "
                f"threads={spec.num_threads}).\n"
                f"Objective: {spec.description}\n"
                "Required ABI:\n"
                "- `const int32_t ACTUATOR_REPLACED_COUNT = 1;`\n"
                "- `AtokCtx* atok_init(const uint8_t* table_bytes, size_t table_len, int32_t num_threads);`\n"
                "- `void atok_free(AtokCtx* ctx);`\n"
                "- `int64_t atok_encode_batch(AtokCtx* ctx, const uint8_t* text_buf, const uint64_t* doc_offsets, "
                "int32_t num_docs, int32_t add_special_tokens, int32_t* out_ids, uint64_t* out_offsets, size_t out_capacity);`\n"
                "Return a single fenced ```c block complying strictly with the C11 header allowlist."
            )
            out.append(
                EnvironmentTask(
                    prompt=prompt,
                    answer=spec.op_family,
                    metadata=meta,
                    task_id=spec.task_id,
                    system_prompt=_SYSTEM_PROMPT_C11,
                )
            )
        return out

    def grade(
        self,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any],
        *,
        evaluator: Callable[[str, TokenizerTaskSpec], VerificationReceipt] | None = None,
        tokenizer_or_path: Any = None,
        quick: bool = False,
    ) -> TokenizerBenchGrade:
        row = task_row(task)
        task_id = str(row.get("task_id") or "")
        op_family = str(row.get("op_family") or row.get("answer") or "")
        spec = self._spec_by_id.get(task_id)
        if spec is None:
            matching = [s for s in self._catalog if s.op_family == op_family]
            if not matching:
                return TokenizerBenchGrade(
                    task_id=task_id,
                    op_family=op_family,
                    compiled=False,
                    parity_passed=False,
                    speedup=None,
                    candidate_us=None,
                    baseline_us=None,
                    reward=0.0,
                    error_class="unknown_task",
                )
            spec = matching[0]

        raw_text = completion_text(completion)
        stripped = strip_think_block(raw_text)
        if stripped is None:
            return TokenizerBenchGrade(
                task_id=spec.task_id,
                op_family=spec.op_family,
                compiled=False,
                parity_passed=False,
                speedup=None,
                candidate_us=None,
                baseline_us=None,
                reward=0.0,
                error_class="truncated_reasoning",
            )

        code = extract_fenced_block(stripped, ("c", "c11", "")) or stripped.strip()
        if not code:
            return TokenizerBenchGrade(
                task_id=spec.task_id,
                op_family=spec.op_family,
                compiled=False,
                parity_passed=False,
                speedup=None,
                candidate_us=None,
                baseline_us=None,
                reward=0.0,
                error_class="empty_candidate",
            )

        if evaluator is not None:
            receipt = evaluator(code, spec)
        else:
            tok_target = tokenizer_or_path if tokenizer_or_path is not None else self._tokenizer_or_path
            if tok_target is None:
                return TokenizerBenchGrade(
                    task_id=spec.task_id,
                    op_family=spec.op_family,
                    compiled=False,
                    parity_passed=False,
                    speedup=None,
                    candidate_us=None,
                    baseline_us=None,
                    reward=0.0,
                    error_class="missing_tokenizer",
                )
            try:
                _, meta = export_atok(tok_target)
            except ActuatorRefusal as exc:
                return TokenizerBenchGrade(
                    task_id=spec.task_id,
                    op_family=spec.op_family,
                    compiled=False,
                    parity_passed=False,
                    speedup=None,
                    candidate_us=None,
                    baseline_us=None,
                    reward=0.0,
                    error_class=str(exc.code or "unsupported_tokenizer_feature"),
                )
            if meta.model_kind_name != spec.model_kind:
                mismatch_msg = (
                    f"Task {spec.task_id!r} ({spec.profile_label}) requires tokenizer model_kind="
                    f"{spec.model_kind!r}, but supplied tokenizer is {meta.model_kind_name!r}."
                )
                return TokenizerBenchGrade(
                    task_id=spec.task_id,
                    op_family=spec.op_family,
                    compiled=False,
                    parity_passed=False,
                    speedup=None,
                    candidate_us=None,
                    baseline_us=None,
                    reward=0.0,
                    error_class="tokenizer_family_mismatch",
                    receipt=VerificationReceipt(
                        status="FAIL",
                        correct=False,
                        compiled=False,
                        isolation_mode=self._isolation,
                        worker_tier="docker_cpu_untrusted",
                        replaced_count=0,
                        known_knobs_only=True,
                        op_family=spec.op_family,
                        backend="cpu_c11",
                        error_class="tokenizer_family_mismatch",
                        error_message=mismatch_msg,
                    ),
                )
            receipt = verify_cpu_c11_candidate(
                candidate_source=code,
                tokenizer_or_path=tok_target,
                op_family=spec.op_family,
                isolation=self._isolation,
                docker_image=self._docker_image,
                quick=quick,
                num_threads=spec.num_threads,
            )

        parity_ok = bool(receipt.correct and receipt.status == "PASS")
        timing = receipt.timing
        valid_timing = bool(parity_ok and timing is not None and timing.valid)
        speedup = timing.speedup if valid_timing and timing is not None else None
        cand_us = timing.candidate_us if valid_timing and timing is not None else None
        base_us = timing.baseline_us if timing is not None else None

        if not parity_ok:
            reward = 0.0
        elif speedup is not None and speedup > 1.0:
            bonus = min(0.5, 0.5 * (math.log2(speedup) / 2.0))
            reward = 0.5 + bonus
        else:
            reward = 0.5

        return TokenizerBenchGrade(
            task_id=spec.task_id,
            op_family=spec.op_family,
            compiled=receipt.compiled,
            parity_passed=parity_ok,
            speedup=speedup,
            candidate_us=cand_us,
            baseline_us=base_us,
            reward=reward,
            error_class=receipt.error_class,
            receipt=receipt,
        )

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        resolved_task = (
            task
            if task is not None
            else (state["task"] if isinstance(state, Mapping) and "task" in state else state)
        )
        return self.grade(completion, resolved_task).reward

    def summarize_results(
        self,
        grades: Sequence[TokenizerBenchGrade],
        *,
        baseline_parity: Sequence[int | bool] | None = None,
        baseline_speedups: Sequence[float] | None = None,
        alpha: float = ALPHA,
    ) -> dict[str, Any]:
        return summarize_tokenizer_bench(
            grades,
            baseline_parity=baseline_parity,
            baseline_speedups=baseline_speedups,
            alpha=alpha,
        )
