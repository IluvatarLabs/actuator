"""Judge quantized model artifacts against the 16-bit model they were made from, on unseen
rows across GGUF, MLX, vLLM (compressed-tensors), and TorchAO runtimes.

For GGUF exports, ``actuator export RUN/export-native --gguf --quant ...`` converts the run's
model to one 16-bit GGUF and quantizes it to each requested type; then it calls
:func:`judge_export` with the quantized files and that 16-bit file as ``base``, and deletes
the 16-bit file after judging so the model is converted once. Called without ``base``, the
reference is converted from ``run_dir/export-native`` (or ``reference_model``) using
llama.cpp's converter (``convert_hf_to_gguf.py --outtype auto``) into a temporary staging
folder beside the files and deleted afterward. Each file is scored with ``llama-perplexity``
(saving the 16-bit logits via ``--kl-divergence-base`` at a safe short window capped at
:data:`MAX_KLD_CONTEXT` tokens, then scoring each quantized file with ``--kl-divergence``),
timed with ``llama-bench``, and optionally compared on greedy short-horizon rollouts
(``divergence_at_32`` + EOS/repetition-loop ``sanity``) via loopback ``llama-server``.

For cross-runtime evaluation, :func:`judge_artifact` auto-detects or dispatches across
``gguf``, ``mlx``, ``vllm``, and ``torchao`` on the same unseen rows or an external
``--data FILE`` (refusing any overlap with ``calibration_file``), keeping 16-bit reference
and quantized weights strictly sequential in memory so they never coexist in VRAM or unified
RAM.

The result is written to ``quantized.json`` with its ``quantized.json.sha256`` digest beside
it (:func:`~actuator.audit.evidence.write_with_digest`). Stdlib-only at import time: runtime
ML libraries are loaded lazily only when their runtime is invoked.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.actuators.export import inspect_artifact
from actuator.actuators.quantize import (
    _needs_no_mtp,
    _strip_zero_qwen35_output_biases,
    kept_model,
    refuse_dropped_output,
)
from actuator.audit.evidence import digest_file, write_with_digest
from actuator.errors import ActuatorRefusal, install_command

__all__ = [
    "CONTEXT",
    "GGUF_KV_TYPES",
    "MAX_KLD_CONTEXT",
    "MLX_KV_BITS",
    "QUANTIZED_FILE",
    "RUNTIMES",
    "SCHEMA",
    "TORCHAO_KV_TYPES",
    "VLLM_KV_TYPES",
    "build_llama_server_rollout_cmd",
    "check_calibration_eval_overlap",
    "compute_kld_metrics",
    "compute_rollout_divergence",
    "detect_runtime",
    "evaluate_rollout_sanity",
    "judge_artifact",
    "judge_export",
    "judge_lora_gguf",
    "parse_llama_server_completion_logprobs",
    "plan_llama_server_offload",
    "resolve_complete_gguf_shards",
    "resolve_llama_server_bin",
]

SCHEMA = "actuator.quantized/v1"
QUANTIZED_FILE = "quantized.json"
CONTEXT = 512
"""``llama-perplexity``'s default window (``params.n_ctx = 512``, ``perplexity.cpp:1992``)."""

MAX_KLD_CONTEXT = 2048
"""Hard safety ceiling on the per-window token length passed to ``llama-perplexity`` and
short-window KLD scoring across all runtimes (prevents multi-gigabyte logit-dump blowups)."""

RUNTIMES = ("gguf", "mlx", "vllm", "torchao")

GGUF_KV_TYPES = frozenset({"f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"})
"""KV-cache types accepted by ``llama-perplexity``, ``llama-bench``, and ``llama-server``."""

VLLM_KV_TYPES = frozenset({"f16", "bf16", "fp8", "auto"})
"""KV-cache types accepted for vLLM quantized evaluation."""

TORCHAO_KV_TYPES = frozenset({"f16", "bf16"})
"""KV-cache types accepted for TorchAO quantized evaluation."""

MLX_KV_BITS = frozenset({4, 8})
"""KV-cache bit depths accepted by ``mlx_lm``."""

_SHORT = re.compile(r"you need at least (\d+) tokens.*?tokenizes to only (\d+) tokens", re.DOTALL)
"""What ``llama-perplexity`` logs, and then exits 0, when the text is shorter than two windows
(``perplexity.cpp:478-482``)."""

_HEADER = 12
"""The logits file's header alone, ``_logits_`` and the window (``perplexity.cpp:458-467``): all
it holds when the text was too short."""

_NAMED = re.compile(r"^model-(.+)\.gguf$")
"""``actuator export``'s name for one of several types (``model-<type>.gguf``); a lone type is
``model.gguf``, whose type is taken from ``llama-bench``'s own name for the file
(:func:`_speed`)."""

_STATISTICS = {
    "kld_mean": re.compile(r"Mean\s+KLD:\s*(-?[\d.]+)"),
    "kld_stderr": re.compile(r"Mean\s+KLD:\s*-?[\d.]+\s*[^\w\s]\s*([\d.]+)"),
    "kld_max": re.compile(r"Maximum KLD:\s*(-?[\d.]+)"),
    "delta_ppl": re.compile(r"Mean PPL\(Q\)-PPL\(base\)\s*:\s*(-?[\d.]+)"),
    "top_token_agreement": re.compile(r"Same top p:\s*(-?[\d.]+)"),
    "top_token_agreement_stderr": re.compile(r"Same top p:\s*-?[\d.]+\s*[^\w\s]\s*([\d.]+)\s*%"),
}
"""The lines ``llama-perplexity --kl-divergence`` prints (``perplexity.cpp:1926``, ``:1938``,
``:1920``, ``:1984``). "Same top p" and its ``±`` are percentages. The ``±`` of a mean is the
standard error over the tokens scored (``mean_and_uncertainty``, ``perplexity.cpp``): on a few
thousand tokens two files' KLD often differ by less than it, which a mean alone does not show.
``[^\\w\\s]`` is that sign, whatever an output encoding makes of it."""

_REQUIRED = ("kld_mean", "delta_ppl", "top_token_agreement")
"""Without every one of these printed, no comparison was made."""

_NOT_COMPARED = "The comparison with the full-size model did not run"
"""How every refusal here begins: the step's own words in the export's account
(``actuators/quantize.py``, "Comparing the smaller file with the full-size model")."""


def _safe_eval_context(context: int) -> int:
    """Clamp the KLD window strictly to ``[128, MAX_KLD_CONTEXT]`` so ``llama-perplexity`` never
    receives a huge context (such as 32768)."""
    if not isinstance(context, int) or isinstance(context, bool) or context <= 0:
        raise ActuatorRefusal(f"{_NOT_COMPARED}: context must be a positive integer, got {context!r}.")
    return max(128, min(context, MAX_KLD_CONTEXT))


def _vllm_kv_cache_dtype(kv_quant: str | None) -> str:
    """Normalize a user ``kv_quant`` value to vLLM's accepted ``kv_cache_dtype``.

    vLLM accepts ``"auto"`` (model's native 16-bit KV cache) and ``"fp8"``; it rejects
    ``"f16"`` and ``"bf16"`` directly, so those map to ``"auto"`` while unsupported values
    are refused with ``code="compat_conflict"``.
    """
    if kv_quant is None:
        return "auto"
    val = str(kv_quant).strip().lower()
    if val in {"auto", "f16", "bf16"}:
        return "auto"
    if val == "fp8":
        return "fp8"
    allowed = ", ".join(sorted(VLLM_KV_TYPES))
    raise ActuatorRefusal(
        f"{_NOT_COMPARED}: vLLM KV-cache quantization accepts {{{allowed}}}, not {kv_quant!r}.",
        code="compat_conflict",
        facts={"runtime": "vllm", "kv_quant": kv_quant},
    )


def _normalize_kv_quant(runtime: str, kv_quant: str | int | None) -> str | int | None:
    """Validate and normalize ``kv_quant`` for ``runtime``."""
    if kv_quant is None:
        return None
    if runtime == "gguf":
        val = str(kv_quant).strip().lower()
        if val not in GGUF_KV_TYPES:
            allowed = ", ".join(sorted(GGUF_KV_TYPES))
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: GGUF KV-cache quantization accepts {{{allowed}}}, not {kv_quant!r}.",
                code="compat_conflict",
                facts={"runtime": "gguf", "kv_quant": kv_quant},
            )
        return val
    if runtime == "mlx":
        raw = str(kv_quant).strip().lower().removeprefix("kv")
        try:
            bits = int(raw)
        except ValueError as exc:
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: MLX KV-cache quantization accepts 4 or 8 bits, not {kv_quant!r}.",
                code="compat_conflict",
                facts={"runtime": "mlx", "kv_quant": kv_quant},
            ) from exc
        if bits not in MLX_KV_BITS:
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: MLX KV-cache quantization accepts 4 or 8 bits, not {kv_quant!r}.",
                code="compat_conflict",
                facts={"runtime": "mlx", "kv_quant": kv_quant},
            )
        return bits
    if runtime == "vllm":
        return _vllm_kv_cache_dtype(str(kv_quant))
    if runtime == "torchao":
        val = str(kv_quant).strip().lower()
        if val not in TORCHAO_KV_TYPES:
            allowed = ", ".join(sorted(TORCHAO_KV_TYPES))
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: TorchAO KV-cache dtype accepts {{{allowed}}}, not {kv_quant!r}.",
                code="compat_conflict",
                facts={"runtime": "torchao", "kv_quant": kv_quant},
            )
        return val
    raise ActuatorRefusal(f"{_NOT_COMPARED}: unknown runtime {runtime!r}.")


def _write_quantized_json(out_dir: Path, document: Mapping[str, Any]) -> None:
    """Serialize ``document`` strictly without NaN/Infinity and write ``quantized.json`` + digest."""
    try:
        encoded = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    except ValueError as exc:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: quantized evaluation produced non-finite values that cannot be "
            f"recorded in {QUANTIZED_FILE} ({exc}).",
            code="runtime_failed",
            facts={"runtime": document.get("runtime")},
        ) from exc
    write_with_digest(out_dir / QUANTIZED_FILE, encoded.encode("utf-8"))


def compute_kld_metrics(
    ref_logprobs: Sequence[Sequence[float]],
    quant_logprobs: Sequence[Sequence[float]],
    target_ids: Sequence[int],
) -> dict[str, Any]:
    """Compute exact ``kld_mean``, ``delta_ppl``, ``ppl_ref``, ``ppl_quant``, and
    ``top_token_agreement`` from aligned per-token log-probability vectors.

    Each row of ``ref_logprobs`` and ``quant_logprobs`` is a log-probability distribution over
    the vocabulary (or unnormalized log-probabilities, which are re-normalized via log-sum-exp
    in float64 so ``KLD(P || P) == 0.0`` exactly). Non-finite logits or metrics are refused
    with ``code="runtime_failed"`` instead of clamping NaN to ``0.0``.
    """
    n = len(ref_logprobs)
    if n == 0 or len(quant_logprobs) != n or len(target_ids) != n:
        raise ValueError(
            "ref_logprobs, quant_logprobs, and target_ids must be non-empty and equal length"
        )
    kld_terms: list[float] = []
    nll_ref_terms: list[float] = []
    nll_q_terms: list[float] = []
    top_matches = 0
    for idx, (r_vec, q_vec, target) in enumerate(
        zip(ref_logprobs, quant_logprobs, target_ids, strict=True)
    ):
        if len(r_vec) != len(q_vec) or not r_vec:
            raise ValueError("vocabulary dimension mismatch between reference and quantized logits")
        if not all(math.isfinite(v) for v in r_vec):
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: non-finite reference logits at token position {idx}.",
                code="runtime_failed",
                facts={"stage": "reference", "token": idx},
            )
        if not all(math.isfinite(v) for v in q_vec):
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: non-finite quantized logits at token position {idx}.",
                code="runtime_failed",
                facts={"stage": "quantized", "token": idx},
            )
        r_max = max(r_vec)
        r_lse = r_max + math.log(math.fsum(math.exp(v - r_max) for v in r_vec))
        r_lp = [v - r_lse for v in r_vec]

        q_max = max(q_vec)
        q_lse = q_max + math.log(math.fsum(math.exp(v - q_max) for v in q_vec))
        q_lp = [v - q_lse for v in q_vec]

        tok_kld = math.fsum(math.exp(rp) * (rp - qp) for rp, qp in zip(r_lp, q_lp, strict=True))
        if not math.isfinite(tok_kld):
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: non-finite token KLD at position {idx}.",
                code="runtime_failed",
                facts={"token": idx},
            )
        kld_terms.append(max(0.0, tok_kld))

        tgt = int(target)
        if not (0 <= tgt < len(r_lp)):
            raise ValueError(f"target token id {tgt} out of range for vocab size {len(r_lp)}")
        nll_ref_terms.append(-r_lp[tgt])
        nll_q_terms.append(-q_lp[tgt])

        r_top = max(range(len(r_lp)), key=r_lp.__getitem__)
        q_top = max(range(len(q_lp)), key=q_lp.__getitem__)
        if r_top == q_top:
            top_matches += 1

    raw_kld_mean = math.fsum(kld_terms) / n
    mean_nll_ref = math.fsum(nll_ref_terms) / n
    mean_nll_q = math.fsum(nll_q_terms) / n
    top_token_agreement = top_matches / n
    if not all(
        math.isfinite(v)
        for v in (raw_kld_mean, mean_nll_ref, mean_nll_q, top_token_agreement)
    ):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: non-finite aggregate metrics encountered during KLD scoring.",
            code="runtime_failed",
        )
    kld_mean = max(0.0, raw_kld_mean)
    ppl_ref = math.exp(min(mean_nll_ref, 80.0))
    ppl_quant = math.exp(min(mean_nll_q, 80.0))
    delta_ppl = ppl_quant - ppl_ref
    if not all(math.isfinite(v) for v in (kld_mean, ppl_ref, ppl_quant, delta_ppl)):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: non-finite perplexity encountered during KLD scoring.",
            code="runtime_failed",
        )
    return {
        "kld_mean": kld_mean,
        "delta_ppl": delta_ppl,
        "ppl_ref": ppl_ref,
        "ppl_quant": ppl_quant,
        "top_token_agreement": top_token_agreement,
        "tokens_scored": n,
    }


def compute_rollout_divergence(
    ref_token_seqs: Sequence[Sequence[int]],
    quant_token_seqs: Sequence[Sequence[int]],
    *,
    rollout_tokens: int = 32,
) -> dict[str, Any]:
    """Compare greedy short-horizon rollouts (default 32 tokens) token-by-token between the
    16-bit reference and the quantized model.

    Returns ``exact_match_rate`` (fraction of prompts matching identically),
    ``token_match_rate_32`` (mean matching-prefix share across prompts),
    ``mean_first_divergent_token`` (mean 0-based first mismatch index over divergent prompts, or
    ``None`` when all prompts match identically), ``mean_prefix_tokens``, and
    ``divergent_prompts``.
    """
    n = min(len(ref_token_seqs), len(quant_token_seqs))
    cap = max(1, int(rollout_tokens))
    if n == 0:
        return {
            "n_prompts": 0,
            "rollout_tokens": cap,
            "exact_match_rate": None,
            "token_match_rate_32": None,
            "mean_first_divergent_token": None,
            "mean_prefix_tokens": None,
            "divergent_prompts": 0,
        }
    exact_matches = 0
    prefix_rates: list[float] = []
    prefix_lengths: list[int] = []
    first_divs: list[int] = []
    for ref_raw, quant_raw in zip(ref_token_seqs[:n], quant_token_seqs[:n], strict=True):
        r_seq = [int(t) for t in ref_raw[:cap]]
        q_seq = [int(t) for t in quant_raw[:cap]]
        prefix = 0
        limit = min(len(r_seq), len(q_seq))
        while prefix < limit and r_seq[prefix] == q_seq[prefix]:
            prefix += 1
        prefix_lengths.append(prefix)
        if r_seq == q_seq:
            exact_matches += 1
            prefix_rates.append(1.0)
        else:
            first_divs.append(prefix)
            denom = max(len(r_seq), len(q_seq), 1)
            prefix_rates.append(prefix / denom)
    return {
        "n_prompts": n,
        "rollout_tokens": cap,
        "exact_match_rate": exact_matches / n,
        "token_match_rate_32": math.fsum(prefix_rates) / n,
        "mean_first_divergent_token": (
            (math.fsum(first_divs) / len(first_divs)) if first_divs else None
        ),
        "mean_prefix_tokens": math.fsum(prefix_lengths) / n,
        "divergent_prompts": len(first_divs),
    }


def evaluate_rollout_sanity(
    ref_texts: Sequence[str],
    quant_texts: Sequence[str],
    *,
    eos_ref: Sequence[bool] | None = None,
    eos_quant: Sequence[bool] | None = None,
    rollout_tokens: int = 32,
) -> dict[str, Any]:
    """Check greedy rollout completions for repetition loops, empty/corrupted output, and EOS
    regressions by delegating directly to :func:`actuator.eval.sanity.check_generation_sanity`.

    Short prefix rollouts (``rollout_tokens < 128``) deliberately truncate replies before normal
    completion, so hitting the token cap is only treated as an EOS failure when the full reply
    horizon is checked (``rollout_tokens >= 128``) or when prompts that stopped cleanly on the
    reference model systematically fail to stop on the quantized model.
    """
    from actuator.eval.sanity import check_generation_sanity

    n = min(len(ref_texts), len(quant_texts))
    if n == 0:
        return {
            "passed": True,
            "warnings": [],
            "n_examples": 0,
            "eos_rate_ref": None,
            "eos_rate_quant": None,
            "ref_issues": {"empty": 0, "loop": 0, "garbage": 0, "failed": 0},
            "quant_issues": {"empty": 0, "loop": 0, "garbage": 0, "failed": 0},
            "p_value": 1.0,
        }
    eos_r = list(eos_ref[:n]) if eos_ref is not None and len(eos_ref) >= n else None
    eos_q = list(eos_quant[:n]) if eos_quant is not None and len(eos_quant) >= n else None
    full_eos = int(rollout_tokens) >= 128 or (eos_r is not None and all(eos_r))
    report = check_generation_sanity(
        ref_texts[:n],
        quant_texts[:n],
        eos_base=eos_r if full_eos else None,
        eos_trained=eos_q if full_eos else None,
    )
    warnings = list(report.warnings)
    if not full_eos and eos_r is not None and eos_q is not None:
        ref_stops = sum(1 for flag in eos_r if flag)
        dropped = sum(1 for r_flag, q_flag in zip(eos_r, eos_q, strict=True) if r_flag and not q_flag)
        if ref_stops >= 3 and dropped >= max(2, math.ceil(0.5 * ref_stops)):
            warnings.append(
                f"quantized model failed to emit EOS on {dropped} of {ref_stops} prompts "
                f"where the 16-bit reference stopped cleanly"
            )
    eos_rate_ref = (sum(1 for f in eos_r if f) / n) if eos_r is not None else report.eos_rate_base
    eos_rate_quant = (
        (sum(1 for f in eos_q if f) / n) if eos_q is not None else report.eos_rate_trained
    )
    return {
        "passed": not warnings,
        "warnings": warnings,
        "n_examples": report.n_examples,
        "eos_rate_ref": eos_rate_ref,
        "eos_rate_quant": eos_rate_quant,
        "ref_issues": {
            "empty": report.empty_count_base,
            "loop": report.loop_count_base,
            "garbage": report.garbage_count_base,
            "failed": report.failed_count_base,
        },
        "quant_issues": {
            "empty": report.empty_count_trained,
            "loop": report.loop_count_trained,
            "garbage": report.garbage_count_trained,
            "failed": report.failed_count_trained,
        },
        "p_value": report.p_value,
    }


def _normalized_row_texts(path: Path) -> set[str]:
    """Normalized non-empty row texts from a dataset or plain-text calibration file."""
    from actuator.data.rows import validate
    from actuator.eval import heldout

    try:
        validated = validate(path)
        return {
            " ".join(heldout.row_text(row).split())
            for row in validated.rows
            if heldout.row_text(row).strip()
        }
    except ActuatorRefusal:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return {" ".join(line.split()) for line in lines if line.strip()}


def check_calibration_eval_overlap(
    calibration_file: str | Path | None,
    data_file: str | Path | None = None,
    *,
    eval_rows: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Refuse with ``code='calibration_eval_overlap'`` if calibration data and evaluation data
    resolve to the same file, hold identical bytes, or share normalized examples; refuse with
    ``code='calibration_data_missing'`` if an explicitly supplied ``calibration_file`` does not
    exist or cannot be read."""
    if calibration_file is None:
        return
    cal_path = Path(calibration_file).expanduser()
    if data_file is not None:
        eval_path = Path(data_file).expanduser()
        if cal_path.resolve() == eval_path.resolve():
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: calibration_file and data_file point to the same file "
                f"({eval_path}). Pass disjoint calibration and evaluation files.",
                code="calibration_eval_overlap",
                facts={"calibration_file": str(cal_path), "data_file": str(eval_path)},
            )
    if not cal_path.is_file():
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: calibration_file not found at {cal_path}. Provide a readable "
            f"calibration file so overlap with evaluation data can be verified.",
            code="calibration_data_missing",
            facts={"calibration_file": str(cal_path)},
        )
    try:
        with cal_path.open("rb"):
            pass
    except OSError as exc:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: calibration_file at {cal_path} could not be read ({exc}).",
            code="calibration_data_missing",
            facts={"calibration_file": str(cal_path), "error": str(exc)},
        ) from exc
    if data_file is not None:
        eval_path = Path(data_file).expanduser()
        if eval_path.is_file():
            try:
                cal_digest = digest_file(cal_path)
            except OSError as exc:
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: calibration_file at {cal_path} could not be read ({exc}).",
                    code="calibration_data_missing",
                    facts={"calibration_file": str(cal_path), "error": str(exc)},
                ) from exc
            if cal_digest == digest_file(eval_path):
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: calibration_file ({cal_path.name}) and data_file "
                    f"({eval_path.name}) have identical contents. Pass disjoint evaluation data.",
                    code="calibration_eval_overlap",
                    facts={"calibration_file": str(cal_path), "data_file": str(eval_path)},
                )
    from actuator.eval import heldout

    if eval_rows is not None:
        eval_texts = {
            " ".join(heldout.row_text(row).split())
            for row in eval_rows
            if heldout.row_text(row).strip()
        }
    elif data_file is not None and Path(data_file).expanduser().is_file():
        eval_texts = _normalized_row_texts(Path(data_file).expanduser())
    else:
        return
    if not eval_texts:
        return
    try:
        cal_texts = _normalized_row_texts(cal_path)
    except OSError as exc:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: calibration_file at {cal_path} could not be read ({exc}).",
            code="calibration_data_missing",
            facts={"calibration_file": str(cal_path), "error": str(exc)},
        ) from exc
    overlap = cal_texts & eval_texts
    if overlap:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: calibration_file ({cal_path.name}) overlaps with evaluation data "
            f"on {len(overlap)} example{'s' if len(overlap) != 1 else ''}. Pass a disjoint "
            f"evaluation file so quantization quality is measured on unseen text.",
            code="calibration_eval_overlap",
            facts={
                "calibration_file": str(cal_path),
                "data_file": str(data_file) if data_file is not None else None,
                "overlap_rows": len(overlap),
            },
        )


def _prompt_from_row(row: Mapping[str, Any]) -> str:
    """Derive a clean continuation/question prompt from any validated Actuator row."""
    from actuator.eval import heldout

    if "prompt" in row or "messages" in row:
        text = heldout.prompt_text(row).strip()
        if text:
            return text
    raw = heldout.row_text(row).strip()
    if not raw:
        return ""
    words = raw.split()
    if len(words) <= 8:
        return raw
    half = max(6, min(48, len(words) // 2))
    return " ".join(words[:half])


def _rollout_question(row: Mapping[str, Any]) -> str | list[dict[str, Any]]:
    """What a greedy rollout asks for one row, in its own form: a conversation's turns before
    its last answer, or a prompt given as turns (``heldout.question``), which the runtime lays
    out with the model's own chat template, as the model is asked in use and as the run's
    verdict asks it; otherwise text (:func:`_prompt_from_row`), continued as written."""
    from actuator.eval import heldout

    asked = heldout.question(row) if ("messages" in row or "prompt" in row) else None
    if isinstance(asked, list) and asked:
        return [dict(turn) for turn in asked]
    return _prompt_from_row(row)


def _rollout_thinking_for_tokenizer(
    tokenizer: Any, rows: Sequence[Mapping[str, Any]]
) -> bool | None:
    """The thinking setting greedy rollouts of chat rows ask with for an already-loaded
    ``tokenizer``: ``False`` where the chat template reads ``enable_thinking`` and no row's
    answer holds reasoning; otherwise ``None``, the template's own default."""
    try:
        from actuator.adapters.trl.appliance import _scan_chat_reasoning, reads_thinking
    except ImportError:
        return None
    if not reads_thinking(getattr(tokenizer, "chat_template", None)):
        return None
    has_chat, has_reasoning = _scan_chat_reasoning(tokenizer, rows)
    return False if has_chat and not has_reasoning else None


def _rollout_thinking(model_dir: Path | None, rows: Sequence[Mapping[str, Any]]) -> bool | None:
    """The thinking setting greedy rollouts of chat rows ask with, by the rule the run's verdict
    and ``actuator chat`` follow (``adapters/trl/appliance.thinking_setting``): off (``False``)
    where the chat template reads ``enable_thinking`` and no row's answer holds reasoning;
    otherwise ``None``, the template's own default. Read from the 16-bit model's tokenizer;
    ``None`` where there is none to read (a GGUF judged against a GGUF) or transformers is not
    installed."""
    if model_dir is None or not (model_dir / "tokenizer_config.json").is_file():
        return None
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    except (OSError, ValueError):  # recorded as the template's default (quantized.json)
        return None
    return _rollout_thinking_for_tokenizer(tokenizer, rows)


def _render_rollout_prompt(
    tokenizer: Any,
    prompt: str | Sequence[Mapping[str, Any]],
    *,
    template_kwargs: Mapping[str, Any] | None = None,
) -> tuple[str, bool]:
    """Render a rollout prompt for ``tokenizer``, returning ``(text, templated)``.

    Message lists are laid out via ``tokenizer.apply_chat_template(..., tokenize=False,
    add_generation_prompt=True)`` (forwarding ``template_kwargs`` such as ``enable_thinking``
    when supported) so Torch, vLLM, MLX, and GGUF share the exact same chat framing; plain
    strings are returned untouched with ``templated=False``.
    """
    if isinstance(prompt, str):
        return prompt, False
    turns = [dict(turn) for turn in prompt]
    if not turns:
        return "", False
    if getattr(tokenizer, "chat_template", None) is not None and hasattr(
        tokenizer, "apply_chat_template"
    ):
        kwargs = dict(template_kwargs or {})
        try:
            rendered = tokenizer.apply_chat_template(
                turns,
                tokenize=False,
                add_generation_prompt=True,
                **kwargs,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                turns,
                tokenize=False,
                add_generation_prompt=True,
            )
        return str(rendered), True
    return (
        "\n".join(str(m.get("content", "")) for m in turns if str(m.get("content", "")).strip()),
        False,
    )


def _load_eval_rows(
    run_dir: Path | None,
    data_file: str | Path | None,
    calibration_file: str | Path | None = None,
) -> tuple[list[dict[str, Any]], str, list[str], list[str | list[dict[str, Any]]]]:
    """Load evaluation rows from ``data_file`` (preferred when passed) or ``run_dir``'s unseen
    split, checking calibration/eval disjointness and preserving chat turn structure for
    rollouts."""
    from actuator.eval import heldout

    if data_file is not None:
        path = Path(data_file).expanduser()
        check_calibration_eval_overlap(calibration_file, path)
        if not path.is_file():
            raise ActuatorRefusal(f"{_NOT_COMPARED}: evaluation data file not found at {path}.")
        _, rows = heldout.rows_for(str(path))
        check_calibration_eval_overlap(calibration_file, path, eval_rows=rows)
    elif run_dir is not None:
        from actuator.audit.receipt import read_receipt

        if (run_dir / "receipt.json").is_file():
            dataset: Any = read_receipt(run_dir)["run"].get("dataset")
        else:
            split_train = run_dir / "data" / "train.jsonl"
            dataset = str(split_train) if split_train.is_file() else None
        found = heldout.unseen(dataset)
        if found is None:
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: it runs on the examples the run held back, and this "
                f"run's data ({dataset}) was not split by Actuator. Runs Actuator trains always are."
            )
        rows = found[1]
        check_calibration_eval_overlap(calibration_file, eval_rows=rows)
    else:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: pass either a training run directory with a held-out split or "
            f"--data FILE with unseen evaluation examples."
        )
    row_texts = [heldout.row_text(row) for row in rows]
    joined = "\n\n".join(row_texts) + "\n"
    prompts: list[str | list[dict[str, Any]]] = [
        q
        for q in (_rollout_question(row) for row in rows)
        if (q.strip() if isinstance(q, str) else bool(q))
    ]
    return rows, joined, row_texts, prompts


def detect_runtime(quantized_path: str | Path) -> str:
    """Auto-detect the serving runtime for ``quantized_path``: ``gguf``, ``mlx``, ``vllm``, or
    ``torchao``."""
    path = Path(quantized_path).expanduser()
    if not path.exists():
        raise ActuatorRefusal(f"{_NOT_COMPARED}: quantized artifact not found at {path}.")
    if path.is_file():
        if path.suffix.lower() == ".gguf":
            return "gguf"
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: cannot detect runtime for file {path.name}; expected a .gguf file "
            f"or a quantized model directory."
        )
    if list(path.glob("*.gguf")):
        return "gguf"
    cfg_path = path / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: could not read {cfg_path}: {exc}"
            ) from exc
        qcfg = cfg.get("quantization_config")
        if isinstance(qcfg, Mapping):
            method = str(qcfg.get("quant_method") or "").strip().lower()
            if method in {"compressed-tensors", "compressed_tensors"} or "config_groups" in qcfg:
                return "vllm"
            if method == "torchao" or "quant_type" in qcfg:
                return "torchao"
            if "bits" in qcfg and "group_size" in qcfg and not method:
                return "mlx"
        if isinstance(cfg.get("quantization"), Mapping):
            return "mlx"
    raise ActuatorRefusal(
        f"{_NOT_COMPARED}: could not detect a quantized runtime (gguf, mlx, vllm, or torchao) "
        f"from {path}. Pass runtime explicitly if the directory uses a custom layout."
    )


def _tool(name: str, *, tools_dir: Path | None = None) -> Path:
    """One of llama.cpp's programs where the installer or auto-bootstrap put them, as
    ``actuator export`` finds ``llama-quantize``: ``<sys.prefix>/llama.cpp`` or
    ``~/.cache/actuator/llama.cpp``. For ``llama-server``, honors an explicit
    ``ACTUATOR_LLAMA_SERVER_BIN`` environment override (for example a host CUDA build)."""
    from actuator.actuators._gguf_tools import LLAMA_CPP, locate_tools

    if name == "llama-server":
        env_bin = os.environ.get("ACTUATOR_LLAMA_SERVER_BIN", "").strip()
        if env_bin:
            cand = Path(env_bin).expanduser()
            if not cand.is_file():
                resolved_which = shutil.which(env_bin)
                if resolved_which:
                    cand = Path(resolved_which)
            if not cand.is_file():
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: ACTUATOR_LLAMA_SERVER_BIN points to {env_bin!r}, which does not exist.",
                    code="export_tools_missing",
                    facts={"tool": "llama-server", "env": "ACTUATOR_LLAMA_SERVER_BIN", "path": env_bin},
                )
            return cand.absolute()

    exe = f"{name}.exe" if os.name == "nt" and not name.endswith(".exe") else name
    if tools_dir is not None:
        candidate = tools_dir / "bin" / exe
        if candidate.is_file():
            return candidate
    path = (locate_tools(need_perplexity=True) / "bin" / exe).absolute()
    if not path.is_file():
        from actuator import engine

        # The engine add-on installs llama.cpp's programs only where llama.cpp publishes them
        # and they are not there yet (engine.tools_missing); elsewhere installing it changes
        # nothing. The release the export downloads (ensure_tools) carries this program too.
        engine_line = (
            "The training engine installs llama.cpp's programs: install it from the app. "
            if engine.tools_missing()
            else ""
        )
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: llama.cpp's {name} is not installed beside this Actuator "
            f"(looked for {path}). {engine_line}It comes with llama.cpp's release {LLAMA_CPP}, "
            f"whose programs go in {path.parent}.",
            code="export_tools_missing",
            facts={"tool": "llama.cpp", "path": str(path), "published": engine.tools_published()},
            remedies=({"addon": engine.ADDON},) if engine.tools_missing() else (),
        )
    return path


def _where(log: Path | None) -> str:
    """Where a tool's own output is: the export's log, or above it when it was printed here."""
    return f"its output is in {log}" if log is not None else "its output is above"


def _recorded(match: re.Match[str] | None) -> float | None:
    """The number a :data:`_STATISTICS` pattern found, or ``None`` where it printed none."""
    return float(match.group(1)) if match else None


def _run(command: list[str], log: Path | None, cwd: Path) -> tuple[str, str]:
    """A tool's standard output (``llama-perplexity``'s statistics, ``llama-bench``'s JSON) and
    standard error (the rest), both written, after the command line, to ``log`` (the export's,
    as ``actuators/quantize._start`` writes the other tools'), or printed here without one;
    refused in one plain sentence when it fails. It runs in ``cwd``, an empty folder made for
    it: llama.cpp's programs load every ``libggml-<backend>-*`` library they find in their own
    folder and in the folder they were started in (``ggml_backend_load_best``,
    ``ggml/src/ggml-backend-reg.cpp``), so started from anyone's folder they would run a
    library planted there."""
    import shlex

    done = subprocess.run(
        command, capture_output=True, text=True, errors="replace", check=False, cwd=cwd
    )
    if log is not None:
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"$ {shlex.join(command)}\n{done.stdout}{done.stderr}")
    else:
        print(done.stdout + done.stderr, file=sys.stderr, flush=True)
    if done.returncode != 0:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: llama.cpp's {Path(command[0]).name} stopped with an error "
            f"(exit {done.returncode}); {_where(log)}."
        )
    return done.stdout, done.stderr


def _text(run_dir: Path) -> tuple[str, int]:
    """The run's unseen rows as one text, and how many rows it holds."""
    rows, joined, _, _ = _load_eval_rows(run_dir, None)
    return joined, len(rows)


def _identity(path: Path, *, format_name: str = "gguf") -> dict[str, Any]:
    """An artifact's name-and-byte identity (``inspect_artifact``), its path given as the
    artifact's basename so folders remain portable."""
    return {**inspect_artifact(path, format_name=format_name).as_dict(), "path": path.name}


def _gguf_kv_and_moe_flags(kv_quant: str | None, cpu_moe: int | None) -> list[str]:
    """Extra CLI flags for ``llama-perplexity``, ``llama-bench``, and ``llama-server``."""
    flags: list[str] = []
    if kv_quant is not None:
        flags += ["-ctk", kv_quant, "-ctv", kv_quant, "-fa", "on"]
    if cpu_moe is not None and cpu_moe > 0:
        flags += ["-ncmoe", str(cpu_moe)]
    return flags


def _speed(
    bench: Path,
    file: Path,
    log: Path | None,
    cwd: Path,
    *,
    kv_quant: str | None = None,
    cpu_moe: int | None = None,
) -> dict[str, Any]:
    """``llama-bench``'s mean tokens per second for the prompt and for generation, and what it
    measured them on: ``measured_on`` (``backends``, the processor or graphics card it names,
    its threads), so a speed read on a processor is never taken for a graphics card's, and
    ``type``, its own name for the file after the architecture and size that name starts with
    (the architecture, the size in billions, then the type), for a file whose name does not say
    its type."""
    cmd = [str(bench), "-m", str(file), "-o", "json", *_gguf_kv_and_moe_flags(kv_quant, cpu_moe)]
    results = json.loads(_run(cmd, log, cwd)[0] or "[]")
    speed: dict[str, Any] = {
        "prompt_tokens_per_second": None,
        "generated_tokens_per_second": None,
        "measured_on": None,
        "type": None,
    }
    for result in results:
        key = "generated_tokens_per_second" if result.get("n_gen") else "prompt_tokens_per_second"
        speed[key] = float(result["avg_ts"])
        backends = str(result.get("backends") or "").strip()
        named = str(result.get("model_type") or "").split(" ")[2:]
        if backends and speed["measured_on"] is None:
            # Its graphics card's name where it used one, else its processor's.
            named_device = "gpu_info" if backends.upper() != "CPU" else "cpu_info"
            speed["measured_on"] = {
                "backends": backends,
                "device": str(result.get(named_device) or "").strip() or None,
                "threads": result.get("n_threads"),
            }
        if named and speed["type"] is None:
            speed["type"] = " ".join(named)
    return speed


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_json(url: str, payload: Mapping[str, Any], *, timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return dict(json.loads(resp.read().decode("utf-8")))


_COMPLETION_WAIT = 1800.0
"""Seconds one greedy rollout may take: a 16-bit model on a processor reads a 2,048-token prompt
for minutes, and on a busy machine llama.cpp's threads slow many times over. A server that dies
ends the request at once; this bounds only one that hangs."""


def _server_json(
    url: str,
    payload: Mapping[str, Any],
    model_file: Path,
    log: Path | None,
    *,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """:func:`_http_json` against the judging ``llama-server``, its failure refused in one plain
    sentence with the server's own answer (an HTTP error's body names the reason)."""
    try:
        return _http_json(url, payload, timeout=timeout)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()[:300]
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: llama.cpp's llama-server answered HTTP {exc.code} for "
            f"{model_file.name} ({body or exc.reason}); {_where(log)}."
        ) from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: llama.cpp's llama-server stopped answering for {model_file.name} "
            f"({exc}); {_where(log)}."
        ) from exc


def _scaled_startup_timeout(model_file: Path, base_timeout: float = 900.0) -> float:
    """Scale ``llama-server`` startup timeout cleanly for large multi-shard GGUF models (35B–230B+)."""
    env_raw = os.environ.get("ACTUATOR_LLAMA_SERVER_STARTUP_TIMEOUT", "").strip()
    if env_raw:
        try:
            val = float(env_raw)
            if math.isfinite(val) and val > 0:
                return val
        except ValueError:
            pass
    from actuator.compress._gguf_contracts import resolve_gguf_shard_paths

    shards = resolve_gguf_shard_paths(model_file) or ((model_file,) if model_file.is_file() else ())
    total_bytes = 0
    for shard in shards:
        try:
            total_bytes += shard.stat().st_size
        except OSError:
            pass
    total_gib = total_bytes / float(1024**3)
    scaled = 600.0 + total_gib * 15.0
    return min(3600.0, max(float(base_timeout), scaled))


def _gguf_rollouts(
    server_bin: Path,
    model_file: Path,
    prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    *,
    rollout_tokens: int,
    eval_context: int,
    kv_quant: str | None,
    cpu_moe: int | None,
    log: Path | None,
    cwd: Path,
    template_kwargs: Mapping[str, Any] | None = None,
    startup_timeout: float | None = None,
    lora_gguf: str | Path | None = None,
    timings_out: list[dict[str, Any]] | None = None,
) -> tuple[list[list[int]], list[str], list[bool]]:
    """Run greedy ``rollout_tokens``-token completions for ``prompts`` using a temporary loopback
    ``llama-server`` process with one slot (``-np 1``, so the whole ``-c`` is that slot's),
    terminating it before returning. When ``lora_gguf`` is provided, passes ``--lora <path>``
    to load a GGUF LoRA adapter on top of ``model_file``. A prompt given as chat turns is laid
    out by the file's own chat template, as llama-server lays out a chat (``/apply-template``,
    its chat completion without the generation; ``template_kwargs`` such as ``enable_thinking``);
    text is continued as written. Each prompt is then tokenized as the server's completion
    tokenizes it (``add_special`` and ``parse_special``, server-context.cpp) and sent as those
    token ids; a prompt longer than the window less the rollout keeps its last tokens (and a
    leading BOS), so the reference and adapted/quantized runs read the same ids and none is
    refused for its length. The returned ids are the generated ones without a final
    end-of-generation token, which llama-server appends to them (``process_token``), as the
    PyTorch rollouts drop it."""
    import shlex

    resolved_lora: Path | None = None
    if lora_gguf is not None:
        resolved_lora = Path(lora_gguf).expanduser().absolute()
        if not resolved_lora.is_file():
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: LoRA GGUF file not found at {resolved_lora}.",
                code="incompatible_block",
                facts={"lora_gguf": str(resolved_lora)},
            )

    effective_startup = (
        float(startup_timeout)
        if startup_timeout is not None
        else _scaled_startup_timeout(model_file)
    )
    port = _free_port()
    ctx = max(eval_context, rollout_tokens + 256)
    cmd = [
        str(server_bin),
        "-m",
        str(model_file),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(ctx),
        "-np",
        "1",
        "--no-webui",
        *_gguf_kv_and_moe_flags(kv_quant, cpu_moe),
    ]
    if resolved_lora is not None:
        cmd += ["--lora", str(resolved_lora)]
    srv_log = cwd / f"llama-server-{port}.log"
    with srv_log.open("w", encoding="utf-8") as sink:
        proc = subprocess.Popen(
            cmd, stdout=sink, stderr=subprocess.STDOUT, cwd=cwd
        )
    base_url = f"http://127.0.0.1:{port}"
    try:
        # Waits while the server loads its file (a large 16-bit or 35B/230B MoE file read from
        # disk takes minutes); a server that exits ends the wait at once.
        deadline = time.monotonic() + effective_startup
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, OSError, TimeoutError):
                time.sleep(0.15)
        if not ready:
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: llama.cpp's llama-server did not become ready for "
                f"{model_file.name}; {_where(log)}."
            )
        tokenize = f"{base_url}/tokenize"
        special = {"add_special": True, "parse_special": True}
        bos = [
            int(t)
            for t in _server_json(tokenize, {"content": "", **special}, model_file, log).get(
                "tokens"
            )
            or ()
        ]
        room = max(1, ctx - int(rollout_tokens) - 1)
        token_seqs: list[list[int]] = []
        texts: list[str] = []
        stopped: list[bool] = []
        for prompt in prompts:
            if isinstance(prompt, str):
                text = prompt
            else:
                laid_out = {"messages": [dict(turn) for turn in prompt]}
                if template_kwargs:
                    laid_out["chat_template_kwargs"] = dict(template_kwargs)
                text = str(
                    _server_json(f"{base_url}/apply-template", laid_out, model_file, log).get(
                        "prompt"
                    )
                    or ""
                )
            ids = [
                int(t)
                for t in _server_json(tokenize, {"content": text, **special}, model_file, log).get(
                    "tokens"
                )
                or ()
            ]
            if len(ids) > room:
                head = bos if bos and ids[: len(bos)] == bos else []
                ids = head + ids[len(ids) - (room - len(head)) :]
            t0 = time.monotonic()
            resp = _server_json(
                f"{base_url}/completion",
                {
                    "prompt": ids,
                    "n_predict": int(rollout_tokens),
                    "temperature": 0.0,
                    "top_k": 1,
                    "repeat_penalty": 1.0,
                    "return_tokens": True,
                    "cache_prompt": False,
                },
                model_file,
                log,
                timeout=_COMPLETION_WAIT,
            )
            wall_s = max(1e-6, time.monotonic() - t0)
            content = str(resp.get("content") or "")
            raw_tokens = resp.get("tokens")
            if not isinstance(raw_tokens, list):
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: llama.cpp's llama-server returned no generated token ids "
                    f"for {model_file.name}; {_where(log)}."
                )
            seq = [int(t) for t in raw_tokens]
            eos_flag = resp.get("stop_type") == "eos"
            if eos_flag and seq:
                seq = seq[:-1]
            token_seqs.append(seq[:rollout_tokens])
            texts.append(content)
            stopped.append(eos_flag)
            if timings_out is not None:
                raw_t = resp.get("timings")
                if isinstance(raw_t, Mapping):
                    timings_out.append(
                        {
                            "prompt_n": int(raw_t.get("prompt_n") or len(ids)),
                            "predicted_n": int(raw_t.get("predicted_n") or len(raw_tokens)),
                            "prompt_ms": float(raw_t.get("prompt_ms") or 0.0),
                            "predicted_ms": float(raw_t.get("predicted_ms") or 0.0),
                            "prompt_per_second": (
                                float(raw_t["prompt_per_second"])
                                if raw_t.get("prompt_per_second") is not None
                                else None
                            ),
                            "predicted_per_second": (
                                float(raw_t["predicted_per_second"])
                                if raw_t.get("predicted_per_second") is not None
                                else None
                            ),
                            "wall_seconds": wall_s,
                        }
                    )
                else:
                    timings_out.append(
                        {
                            "prompt_n": len(ids),
                            "predicted_n": len(raw_tokens),
                            "prompt_ms": 0.0,
                            "predicted_ms": wall_s * 1000.0,
                            "prompt_per_second": None,
                            "predicted_per_second": len(raw_tokens) / wall_s if raw_tokens else None,
                            "wall_seconds": wall_s,
                        }
                    )
        return token_seqs, texts, stopped
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
        if srv_log.is_file():
            captured = srv_log.read_text(encoding="utf-8", errors="replace")
            if log is not None:
                with log.open("a", encoding="utf-8") as stream:
                    stream.write(f"$ {shlex.join(cmd)}\n{captured}")
            else:  # as _run prints a tool's output without a log
                print(captured, file=sys.stderr, flush=True)
            try:
                srv_log.unlink()
            except OSError:
                pass


_run_llama_server_rollouts = _gguf_rollouts

_LLAMA_SERVER_FLAGS_CACHE: dict[str, frozenset[str]] = {}
_MOE_TENSOR_RE = re.compile(r"(?:_exps\.|ffn_(?:gate|up|down|gate_up)\.\d+\.)")
_BLK_LAYER_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_CPU_FROZEN_TABLE_TOKENS: tuple[str, ...] = (
    "per_layer_token_embd",
    "embed_tokens_per_layer",
    "engram_embedding",
    "ngram_embedding",
    "ple_embedding",
)


def resolve_llama_server_bin(
    *,
    tools_dir: Path | None = None,
    auto_install: bool = True,
) -> Path:
    """Resolve Actuator's pinned ``llama-server`` binary (honoring ``ACTUATOR_LLAMA_SERVER_BIN``
    and auto-bootstrapping via :func:`actuator.actuators._gguf_tools.ensure_tools` when missing)."""
    try:
        return _tool("llama-server", tools_dir=tools_dir)
    except ActuatorRefusal as exc:
        if (
            not auto_install
            or exc.code != "export_tools_missing"
            or os.environ.get("ACTUATOR_LLAMA_SERVER_BIN", "").strip()
        ):
            raise
    from actuator.actuators._gguf_tools import ensure_tools

    bootstrapped = ensure_tools(need_perplexity=True)
    return _tool("llama-server", tools_dir=bootstrapped)


def _llama_server_supported_flags(server_bin: Path) -> frozenset[str]:
    """Probe ``llama-server --help`` once per binary path for optional CLI flag support."""
    key = str(server_bin)
    cached = _LLAMA_SERVER_FLAGS_CACHE.get(key)
    if cached is not None:
        return cached
    found: set[str] = set()
    try:
        done = subprocess.run(
            [str(server_bin), "--help"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=15.0,
            check=False,
            cwd=str(server_bin.parent),
        )
        text = (done.stdout or "") + "\n" + (done.stderr or "")
        for flag in (
            "--fit",
            "--load-mode",
            "--no-mmap",
            "--cpu-moe",
            "--n-cpu-moe",
            "--no-webui",
            "-sm",
            "--split-mode",
            "--main-gpu",
        ):
            if flag in text:
                found.add(flag)
    except Exception:  # noqa: BLE001
        pass
    res = frozenset(found)
    _LLAMA_SERVER_FLAGS_CACHE[key] = res
    return res


def _default_llama_cpu_threads() -> int:
    """Choose a contention-safe CPU thread count for ``llama-server`` CPU-offloaded MoE decode.

    Spawning one thread per physical core on high-core hosts (e.g. 56 cores) causes severe
    ``ggml`` threadpool barrier stalls whenever another process preempts any core, while CPU MoE
    matvec is memory-bandwidth bound and saturates by ~16 threads.
    """
    physical = 0
    try:
        cpu_root = Path("/sys/devices/system/cpu")
        if cpu_root.is_dir():
            seen_cores: set[tuple[str, str]] = set()
            for entry in cpu_root.iterdir():
                name = entry.name
                if not name.startswith("cpu") or not name[3:].isdigit():
                    continue
                topo = entry / "topology"
                core_p = topo / "core_id"
                pkg_p = topo / "physical_package_id"
                if core_p.is_file():
                    cid = core_p.read_text(encoding="utf-8", errors="replace").strip()
                    pid = pkg_p.read_text(encoding="utf-8", errors="replace").strip() if pkg_p.is_file() else "0"
                    seen_cores.add((pid, cid))
            physical = len(seen_cores)
    except OSError:
        physical = 0
    if physical <= 0:
        logical = os.cpu_count() or 8
        physical = max(1, logical // 2 if logical >= 4 else logical)
    return min(16, max(1, physical - 1 if physical > 4 else physical))


_GGUF_KV_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}


def resolve_complete_gguf_shards(
    model_file: str | Path,
    *,
    manifest_paths: Sequence[str | Path] = (),
    check_header: bool = True,
) -> tuple[Path, ...]:
    """Resolve ``model_file`` to a verified complete tuple of logical GGUF shard paths.

    Preserves logical snapshot symlink filenames (uses ``os.path.abspath``, NEVER ``.resolve()``)
    so Hub multi-shard checkpoints retain their ``*-00001-of-0000N.gguf`` sibling names.
    Fails loudly with :class:`ActuatorRefusal` if any numbered sibling shard is missing or if a
    multi-shard GGUF (via header ``split.count`` or ``manifest_paths``) is passed as a
    non-numbered / dereferenced blob path.
    """
    from actuator.compress._gguf_contracts import GGUF_SHARD_RE
    from actuator.compress._gguf_io import kv_get, read_gguf_header

    raw_path = Path(os.path.abspath(os.path.expanduser(str(model_file))))
    shards: tuple[Path, ...] | None = None

    if raw_path.is_dir():
        ggufs = sorted(
            p for p in raw_path.iterdir() if p.is_file() and p.suffix.lower() == ".gguf"
        )
        if not ggufs:
            raise ActuatorRefusal(
                f"Base GGUF model not found at {raw_path}.",
                code="incompatible_block",
                facts={"model_file": str(raw_path)},
            )
        numbered = [p for p in ggufs if GGUF_SHARD_RE.match(p.name) is not None]
        if numbered:
            raw_path = numbered[0]
        else:
            shards = tuple(ggufs)

    if shards is None:
        match = GGUF_SHARD_RE.match(raw_path.name)
        if match is not None:
            total = int(match.group("total"))
            prefix = match.group("prefix")
            width = len(match.group("index"))
            if total <= 0:
                raise ActuatorRefusal(
                    f"Malformed multi-shard GGUF filename {raw_path.name!r} (total shards={total}).",
                    code="incompatible_block",
                    facts={"model_file": str(raw_path)},
                )
            expected: list[Path] = []
            missing: list[str] = []
            for idx in range(1, total + 1):
                sib = raw_path.parent / f"{prefix}-{idx:0{width}d}-of-{total:0{width}d}.gguf"
                if sib.is_file():
                    expected.append(sib)
                else:
                    missing.append(sib.name)
            if missing:
                raise ActuatorRefusal(
                    f"Multi-shard GGUF {raw_path.name} is incomplete: missing shard(s) "
                    f"{', '.join(missing)} in {raw_path.parent}.",
                    code="incompatible_block",
                    facts={
                        "model_file": str(raw_path),
                        "expected_shards": total,
                        "missing_shards": missing,
                    },
                )
            shards = tuple(expected)
        else:
            if not raw_path.is_file():
                raise ActuatorRefusal(
                    f"Base GGUF model not found at {raw_path}.",
                    code="incompatible_block",
                    facts={"model_file": str(raw_path)},
                )
            shards = (raw_path,)

    manifest_count = len(manifest_paths)
    if manifest_count > 1:
        if GGUF_SHARD_RE.match(shards[0].name) is None:
            raise ActuatorRefusal(
                f"Multi-shard GGUF ({manifest_count} shards in manifest) cannot be served from "
                f"non-numbered filename {shards[0].name!r} (e.g. a dereferenced Hub cache blob). "
                "Use the logical numbered snapshot shard path (*-00001-of-0000N.gguf).",
                code="incompatible_block",
                facts={
                    "model_file": str(shards[0]),
                    "manifest_shards": manifest_count,
                },
            )
        if len(shards) < manifest_count:
            raise ActuatorRefusal(
                f"Multi-shard GGUF {shards[0].name} resolved only {len(shards)} shard(s), "
                f"fewer than the {manifest_count} shard(s) recorded in manifest.",
                code="incompatible_block",
                facts={
                    "model_file": str(shards[0]),
                    "resolved_shards": len(shards),
                    "manifest_shards": manifest_count,
                },
            )

    if check_header:
        hdr0 = read_gguf_header(shards[0])
        split_count = kv_get(hdr0, "split.count")
        if (
            isinstance(split_count, int)
            and not isinstance(split_count, bool)
            and split_count > 1
        ):
            if GGUF_SHARD_RE.match(shards[0].name) is None:
                raise ActuatorRefusal(
                    f"GGUF file {shards[0].name!r} declares split.count={split_count} in its "
                    "header but lacks a numbered shard filename (*-00001-of-0000N.gguf). "
                    "Pass the logical snapshot shard path so llama-server and LoRA GGUF export "
                    "can discover all sibling shards.",
                    code="incompatible_block",
                    facts={
                        "model_file": str(shards[0]),
                        "split_count": split_count,
                    },
                )
            if len(shards) < split_count:
                raise ActuatorRefusal(
                    f"Multi-shard GGUF {shards[0].name} declares split.count={split_count} "
                    f"but only {len(shards)} shard(s) were found.",
                    code="incompatible_block",
                    facts={
                        "model_file": str(shards[0]),
                        "split_count": split_count,
                        "resolved_shards": len(shards),
                    },
                )
    return shards


_ATTN_KV_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:attn_k|attn_v|attn_kv|attn_kv_a|attn_k_b|attn_v_b|k_proj|v_proj)\b",
    re.IGNORECASE,
)
_SSM_RECURRENT_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:ssm_|shortconv|linear_attn|delta_net|rwkv_|wkv_|mamba_)",
    re.IGNORECASE,
)


def _estimate_gguf_kv_cache_bytes_by_layer(
    *,
    n_layers: int,
    context: int,
    parallel: int,
    kv_quant: str | None,
    head_count: Any,
    head_count_kv: Any,
    key_length: Any,
    value_length: Any,
    embedding_length: Any,
    full_attention_interval: Any = None,
    sliding_window: Any = None,
    sliding_window_pattern: Any = None,
    has_ssm_meta: bool = False,
    attn_layers: Collection[int] = (),
    ssm_only_layers: Collection[int] = (),
) -> dict[int, int]:
    """Estimate exact per-layer KV cache bytes from GGUF header and per-layer tensor metadata.

    Excludes recurrent/SSM/linear-attention layers (``head_count_kv[i] == 0``, SSM-only layer
    tensors, or non-full layers under ``full_attention_interval`` without sliding-window
    attention) and bounds sliding-window layers by ``min(context, sliding_window)``.
    """
    if int(n_layers) <= 0:
        return {}
    norm_kv = str(_normalize_kv_quant("gguf", kv_quant)) if kv_quant is not None else "f16"
    elem_bytes = _GGUF_KV_BYTES_PER_ELEM.get(norm_kv, 2.0)
    eff_ctx = max(1, int(context))
    eff_par = max(1, int(parallel))
    eff_layers = int(n_layers)

    def _int_at(val: Any, idx: int, default: int) -> int:
        if isinstance(val, (list, tuple)):
            if 0 <= idx < len(val):
                item = val[idx]
                if isinstance(item, int) and not isinstance(item, bool):
                    return int(item)
            pos = [int(x) for x in val if isinstance(x, int) and not isinstance(x, bool) and x > 0]
            return max(pos) if pos else default
        if isinstance(val, int) and not isinstance(val, bool):
            return int(val)
        return default

    embd = (
        int(embedding_length)
        if isinstance(embedding_length, int) and not isinstance(embedding_length, bool) and embedding_length > 0
        else 0
    )
    full_attn_int = (
        int(full_attention_interval)
        if isinstance(full_attention_interval, int)
        and not isinstance(full_attention_interval, bool)
        and full_attention_interval > 1
        else None
    )
    sw_bool_mask: tuple[bool, ...] | None = None
    if (
        isinstance(sliding_window_pattern, (list, tuple))
        and len(sliding_window_pattern) >= eff_layers
        and all(isinstance(x, bool) for x in sliding_window_pattern[:eff_layers])
    ):
        sw_bool_mask = tuple(bool(x) for x in sliding_window_pattern[:eff_layers])
    sw_pattern = (
        int(sliding_window_pattern)
        if isinstance(sliding_window_pattern, int)
        and not isinstance(sliding_window_pattern, bool)
        and sliding_window_pattern > 1
        else None
    )
    attn_set = set(attn_layers)
    ssm_set = set(ssm_only_layers)
    has_kv_list = isinstance(head_count_kv, (list, tuple)) and len(head_count_kv) > 0
    has_hybrid_kv = has_kv_list and any(
        isinstance(x, int) and not isinstance(x, bool) and x <= 0 for x in head_count_kv
    )
    has_sw_list = isinstance(sliding_window, (list, tuple)) and len(sliding_window) > 0
    scalar_sw = (
        int(sliding_window)
        if isinstance(sliding_window, int)
        and not isinstance(sliding_window, bool)
        and sliding_window > 0
        else None
    )

    kv_by_layer: dict[int, int] = {}
    for lidx in range(eff_layers):
        # 1. Explicit per-layer head_count_kv == 0 marks a recurrent / non-KV layer.
        if has_kv_list:
            h_kv_raw = _int_at(head_count_kv, lidx, 0)
            if h_kv_raw <= 0:
                kv_by_layer[lidx] = 0
                continue
        else:
            h_kv_raw = _int_at(head_count_kv, lidx, 0)

        # 2. Layer tensor evidence (SSM/DeltaNet/Mamba tensors without K/V attention projections).
        if lidx in ssm_set and lidx not in attn_set:
            kv_by_layer[lidx] = 0
            continue

        # 3. Hybrid full_attention_interval header without sliding-window attention (e.g. Qwen3.5/DeltaNet).
        if (
            not has_kv_list
            and full_attn_int is not None
            and lidx not in attn_set
            and (has_ssm_meta or (scalar_sw is None and not has_sw_list))
            and ((lidx + 1) % full_attn_int != 0)
        ):
            kv_by_layer[lidx] = 0
            continue

        hc = _int_at(head_count, lidx, 0)
        default_hd = (embd // hc) if (embd > 0 and hc > 0) else 128
        key_len = _int_at(key_length, lidx, default_hd)
        if key_len <= 0:
            key_len = default_hd
        val_len = _int_at(value_length, lidx, key_len)
        if val_len <= 0:
            val_len = key_len

        if h_kv_raw > 0:
            kv_elems = h_kv_raw * (key_len + val_len)
        elif embd > 0 and hc > 0:
            kv_elems = hc * (key_len + val_len)
        elif embd > 0:
            kv_elems = 2 * embd
        else:
            kv_elems = 2048

        # Per-layer sliding window cap ONLY when per-layer sliding membership is explicitly
        # established (per-layer sliding_window list, full boolean sliding_window_pattern array,
        # or integer stride > 1). Never cap all layers from a bare scalar sliding_window alone
        # (for example Gemma2 emits only scalar sliding_window while alternating full and sliding
        # attention layers).
        layer_ctx = eff_ctx
        if has_sw_list:
            if 0 <= lidx < len(sliding_window):
                raw_lsw = sliding_window[lidx]
                if isinstance(raw_lsw, int) and not isinstance(raw_lsw, bool) and raw_lsw > 0:
                    layer_ctx = min(eff_ctx, int(raw_lsw))
        elif scalar_sw is not None:
            if sw_bool_mask is not None:
                if sw_bool_mask[lidx]:
                    layer_ctx = min(eff_ctx, scalar_sw)
            elif sw_pattern is not None:
                if (lidx + 1) % sw_pattern != 0:
                    layer_ctx = min(eff_ctx, scalar_sw)
            elif (
                sliding_window_pattern is None
                and full_attn_int is not None
                and not (has_ssm_meta or bool(ssm_set) or has_hybrid_kv)
            ):
                if (lidx + 1) % full_attn_int != 0:
                    layer_ctx = min(eff_ctx, scalar_sw)

        kv_by_layer[lidx] = math.ceil(layer_ctx * eff_par * kv_elems * elem_bytes)

    return kv_by_layer


def _estimate_gguf_kv_cache_bytes(
    *,
    n_layers: int,
    context: int,
    parallel: int,
    kv_quant: str | None,
    head_count: Any,
    head_count_kv: Any,
    key_length: Any,
    value_length: Any,
    embedding_length: Any,
) -> int:
    """Estimate exact total KV cache bytes across all attention layers from GGUF header dimensions."""
    by_layer = _estimate_gguf_kv_cache_bytes_by_layer(
        n_layers=max(1, int(n_layers)),
        context=context,
        parallel=parallel,
        kv_quant=kv_quant,
        head_count=head_count,
        head_count_kv=head_count_kv,
        key_length=key_length,
        value_length=value_length,
        embedding_length=embedding_length,
    )
    est_bytes = sum(by_layer.values())
    return max(256 * 1024 * 1024, est_bytes)


def plan_llama_server_offload(
    model_file: str | Path,
    *,
    vram_limit_gb: float | None = None,
    baseline_used_gib: float | None = None,
    context: int = 2048,
    parallel: int = 1,
    gpu_free_bytes: int | None = None,
    cpu_moe: int | bool | None = None,
    kv_quant: str | None = None,
    manifest_paths: Sequence[str | Path] = (),
    server_bin: Path | None = None,
) -> dict[str, Any]:
    """Compute model-agnostic ``llama-server`` offload flags from GGUF headers alone (<5 ms).

    Reads only the GGUF shard headers (zero weight I/O) to classify non-layer tensors, dense
    per-layer weights, MoE expert weights, and attention vs. recurrent/SSM layers; budgets
    per-layer GPU KV cache **jointly** with candidate ``-ngl`` / ``--n-cpu-moe`` layer
    placement (matching llama.cpp's per-device KV allocation so partial offload is never
    falsely rejected); honors measured ``gpu_free_bytes`` (including ``0``); and fails loudly
    when available VRAM cannot fit the requested placement or CUDA workspace.
    """
    from actuator.compress._gguf_io import kv_get, read_gguf_header
    from actuator.recipes.hardware import vram_limit_gib

    shards = resolve_complete_gguf_shards(
        model_file, manifest_paths=manifest_paths, check_header=True
    )

    arch: str | None = None
    block_count: int | None = None
    head_count: Any = None
    head_count_kv: Any = None
    key_length: Any = None
    value_length: Any = None
    embedding_length: Any = None
    full_attention_interval: Any = None
    sliding_window: Any = None
    sliding_window_pattern: Any = None
    has_ssm_meta = False
    non_layer_bytes = 0
    cpu_table_bytes = 0
    dense_by_layer: dict[int, int] = {}
    moe_by_layer: dict[int, int] = {}
    attn_layers: set[int] = set()
    ssm_layers: set[int] = set()
    mtp_layers: set[int] = set()
    seen_tensors: set[str] = set()

    for shard in shards:
        hdr = read_gguf_header(shard)
        if arch is None:
            raw_arch = kv_get(hdr, "general.architecture")
            if isinstance(raw_arch, str) and raw_arch.strip():
                arch = raw_arch.strip()
        if arch is not None:
            if block_count is None:
                bc = kv_get(hdr, f"{arch}.block_count")
                if isinstance(bc, int) and not isinstance(bc, bool) and bc > 0:
                    block_count = int(bc)
            if head_count is None:
                head_count = kv_get(hdr, f"{arch}.attention.head_count")
            if head_count_kv is None:
                head_count_kv = kv_get(hdr, f"{arch}.attention.head_count_kv")
            if key_length is None:
                key_length = kv_get(hdr, f"{arch}.attention.key_length")
            if value_length is None:
                value_length = kv_get(hdr, f"{arch}.attention.value_length")
            if embedding_length is None:
                embedding_length = kv_get(hdr, f"{arch}.embedding_length")
            if full_attention_interval is None:
                full_attention_interval = kv_get(hdr, f"{arch}.full_attention_interval")
            if sliding_window is None:
                sliding_window = kv_get(hdr, f"{arch}.attention.sliding_window")
            if sliding_window_pattern is None:
                sliding_window_pattern = kv_get(hdr, f"{arch}.attention.sliding_window_pattern")
            if not has_ssm_meta:
                for ssm_key in (
                    f"{arch}.ssm.inner_size",
                    f"{arch}.ssm.state_size",
                    f"{arch}.ssm.conv_kernel",
                    f"{arch}.ssm.group_count",
                    f"{arch}.ssm.time_step_rank",
                ):
                    if kv_get(hdr, ssm_key) is not None:
                        has_ssm_meta = True
                        break
        for tinfo in hdr.tensors:
            if tinfo.name in seen_tensors:
                continue
            seen_tensors.add(tinfo.name)
            low_name = tinfo.name.lower()
            # Massive per-layer token/engram lookup tables are held in host RAM by llama.cpp.
            if any(tok in low_name for tok in _CPU_FROZEN_TABLE_TOKENS):
                cpu_table_bytes += int(tinfo.nbytes)
                continue
            m = _BLK_LAYER_RE.match(tinfo.name)
            if m is None:
                non_layer_bytes += int(tinfo.nbytes)
                continue
            lidx = int(m.group(1))
            rest = m.group(2)
            if "nextn." in rest:
                mtp_layers.add(lidx)
                continue
            if _ATTN_KV_TENSOR_RE.search(rest):
                attn_layers.add(lidx)
            elif _SSM_RECURRENT_TENSOR_RE.search(rest):
                ssm_layers.add(lidx)
            if _MOE_TENSOR_RE.search(rest):
                moe_by_layer[lidx] = moe_by_layer.get(lidx, 0) + int(tinfo.nbytes)
            else:
                dense_by_layer[lidx] = dense_by_layer.get(lidx, 0) + int(tinfo.nbytes)

    # Exclude unused MTP/nextn layers that llama.cpp ignores at load time.
    for mtp_idx in mtp_layers:
        dense_by_layer.pop(mtp_idx, None)
        moe_by_layer.pop(mtp_idx, None)
        attn_layers.discard(mtp_idx)
        ssm_layers.discard(mtp_idx)

    ssm_only_layers = ssm_layers - attn_layers
    all_layer_ids = sorted(set(dense_by_layer) | set(moe_by_layer))
    n_layers = (
        int(block_count)
        if (block_count is not None and block_count > 0)
        else ((max(all_layer_ids) + 1) if all_layer_ids else 0)
    )
    total_dense_bytes = sum(dense_by_layer.values())
    total_moe_bytes = sum(moe_by_layer.values())
    total_weight_bytes = non_layer_bytes + total_dense_bytes + total_moe_bytes
    is_moe = total_moe_bytes > 0

    eff_limit_gb = vram_limit_gib(vram_limit_gb)
    if gpu_free_bytes is not None and int(gpu_free_bytes) < 0:
        raise ValueError(f"gpu_free_bytes must be >= 0, got {gpu_free_bytes!r}.")

    # Per-layer KV cache bytes (zero for recurrent/SSM layers; bounded by sliding_window when present).
    kv_by_layer = _estimate_gguf_kv_cache_bytes_by_layer(
        n_layers=n_layers,
        context=context,
        parallel=parallel,
        kv_quant=kv_quant,
        head_count=head_count,
        head_count_kv=head_count_kv,
        key_length=key_length,
        value_length=value_length,
        embedding_length=embedding_length,
        full_attention_interval=full_attention_interval,
        sliding_window=sliding_window,
        sliding_window_pattern=sliding_window_pattern,
        has_ssm_meta=has_ssm_meta,
        attn_layers=attn_layers,
        ssm_only_layers=ssm_only_layers,
    )
    all_kv_bytes = sum(kv_by_layer.values())

    # Reserve headroom for paused trainer CUDA context + CUDA scratch workspace; KV cache is
    # charged jointly ONLY for attention layers placed on GPU by the chosen `-ngl`.
    paused_bytes = int(max(0.6, float(baseline_used_gib or 0.6)) * (1024**3))
    cuda_scratch_bytes = (
        int(1.75 * (1024**3))
        if (eff_limit_gb is None or eff_limit_gb >= 12.0)
        else int(1.25 * (1024**3))
    )

    budget_candidates: list[int] = []
    if eff_limit_gb is not None:
        cap_bytes = int(float(eff_limit_gb) * (1024**3))
        budget_candidates.append(cap_bytes - paused_bytes - cuda_scratch_bytes)
    if gpu_free_bytes is not None:
        budget_candidates.append(int(gpu_free_bytes) - cuda_scratch_bytes)

    has_budget = bool(budget_candidates)
    if has_budget:
        gpu_total_budget = min(budget_candidates)
        if gpu_total_budget < 0:
            scratch_gib = cuda_scratch_bytes / float(1024**3)
            free_desc = (
                f"{int(gpu_free_bytes) / float(1024**3):.2f} GiB free"
                if gpu_free_bytes is not None
                else "free VRAM unreported"
            )
            limit_desc = (
                f"vram_limit_gb={eff_limit_gb:.2f} GiB (paused={paused_bytes / float(1024**3):.2f} GiB)"
                if eff_limit_gb is not None
                else "no explicit vram_limit_gb"
            )
            raise ActuatorRefusal(
                f"Insufficient GPU VRAM for llama-server rollout at context={int(context)} "
                f"(CUDA workspace {scratch_gib:.2f} GiB exceeds available budget: "
                f"{limit_desc}, {free_desc}). "
                "Free GPU memory or increase vram_limit_gb.",
                code="oom",
                facts={
                    "context": int(context),
                    "parallel": int(parallel),
                    "cuda_scratch_gib": round(scratch_gib, 3),
                    "total_kv_est_gib": round(all_kv_bytes / float(1024**3), 3),
                    "vram_limit_gb": eff_limit_gb,
                    "gpu_free_bytes": gpu_free_bytes,
                },
            )
    else:
        gpu_total_budget = total_weight_bytes + all_kv_bytes

    supported = (
        _llama_server_supported_flags(server_bin)
        if server_bin is not None
        else frozenset(
            {
                "--fit",
                "--load-mode",
                "--cpu-moe",
                "--n-cpu-moe",
                "--no-webui",
                "-sm",
                "--split-mode",
                "--main-gpu",
            }
        )
    )

    def _fit_trailing_layers(layer_sizes: Mapping[int, int]) -> tuple[int, int, int]:
        """Jointly fit trailing layers' weights + per-layer KV cache into ``gpu_total_budget``."""
        if gpu_total_budget < non_layer_bytes:
            return 0, 0, 0
        avail = gpu_total_budget - non_layer_bytes
        acc_w = 0
        acc_kv = 0
        fit = 0
        for lidx in range(n_layers - 1, -1, -1):
            lw = layer_sizes.get(lidx, 0)
            lkv = kv_by_layer.get(lidx, 0)
            if acc_w + acc_kv + lw + lkv <= avail:
                acc_w += lw
                acc_kv += lkv
                fit += 1
            else:
                break
        if fit == 0:
            return 0, 0, 0
        return fit, non_layer_bytes + acc_w, acc_kv

    flags: list[str] = []
    chosen_cpu_moe: int | bool | None = None
    chosen_ngl = 999
    est_gpu_weight_bytes = total_weight_bytes
    gpu_kv_bytes = all_kv_bytes
    uses_cpu_offload = False

    if isinstance(cpu_moe, bool):
        if cpu_moe and is_moe:
            if "--cpu-moe" not in supported:
                raise ActuatorRefusal(
                    f"llama-server binary ({server_bin}) does not support --cpu-moe required "
                    "for cpu_moe=True. Upgrade llama.cpp tools.",
                    code="incompatible_block",
                )
            chosen_cpu_moe = True
            uses_cpu_offload = True
            base_gpu = non_layer_bytes + total_dense_bytes
            if not has_budget or (base_gpu + all_kv_bytes <= gpu_total_budget):
                chosen_ngl = 999
                est_gpu_weight_bytes = base_gpu
                gpu_kv_bytes = all_kv_bytes
            else:
                chosen_ngl, est_gpu_weight_bytes, gpu_kv_bytes = _fit_trailing_layers(
                    dense_by_layer
                )
            flags.extend(["--cpu-moe", "-ngl", str(chosen_ngl)])
        else:
            if has_budget and (total_weight_bytes + all_kv_bytes) > gpu_total_budget:
                raise ActuatorRefusal(
                    f"Insufficient GPU VRAM: explicit cpu_moe=False requires "
                    f"{total_weight_bytes / float(1024**3):.2f} GiB weights + "
                    f"{all_kv_bytes / float(1024**3):.2f} GiB KV cache = "
                    f"{(total_weight_bytes + all_kv_bytes) / float(1024**3):.2f} GiB, "
                    f"exceeding available GPU budget {gpu_total_budget / float(1024**3):.2f} GiB.",
                    code="oom",
                    facts={
                        "total_weight_gib": round(total_weight_bytes / float(1024**3), 3),
                        "kv_est_gib": round(all_kv_bytes / float(1024**3), 3),
                        "gpu_total_budget_gib": round(gpu_total_budget / float(1024**3), 3),
                    },
                )
            chosen_ngl = 999
            est_gpu_weight_bytes = total_weight_bytes
            gpu_kv_bytes = all_kv_bytes
            flags.extend(["-ngl", "999"])
    elif isinstance(cpu_moe, int) and cpu_moe > 0 and is_moe:
        n_off = min(n_layers, int(cpu_moe))
        chosen_cpu_moe = n_off
        uses_cpu_offload = True
        if n_off >= n_layers:
            if "--cpu-moe" not in supported:
                raise ActuatorRefusal(
                    f"llama-server binary ({server_bin}) does not support --cpu-moe required "
                    f"for cpu_moe={cpu_moe}. Upgrade llama.cpp tools.",
                    code="incompatible_block",
                )
            base_gpu = non_layer_bytes + total_dense_bytes
            if has_budget and (base_gpu + all_kv_bytes) > gpu_total_budget:
                chosen_ngl, est_gpu_weight_bytes, gpu_kv_bytes = _fit_trailing_layers(
                    dense_by_layer
                )
            else:
                chosen_ngl = 999
                est_gpu_weight_bytes = base_gpu
                gpu_kv_bytes = all_kv_bytes
            flags.extend(["--cpu-moe", "-ngl", str(chosen_ngl)])
        else:
            if "--n-cpu-moe" not in supported:
                raise ActuatorRefusal(
                    f"llama-server binary ({server_bin}) does not support --n-cpu-moe required "
                    f"for explicit cpu_moe={cpu_moe} (< {n_layers} layers). Upgrade llama.cpp "
                    "tools or set cpu_moe=True to offload all MoE experts.",
                    code="incompatible_block",
                )
            gpu_moe = sum(moe_by_layer.get(i, 0) for i in range(n_off, n_layers))
            est_gpu_weight_bytes = non_layer_bytes + total_dense_bytes + gpu_moe
            gpu_kv_bytes = all_kv_bytes
            if has_budget and (est_gpu_weight_bytes + all_kv_bytes) > gpu_total_budget:
                raise ActuatorRefusal(
                    f"Insufficient GPU VRAM: explicit cpu_moe={cpu_moe} places "
                    f"{est_gpu_weight_bytes / float(1024**3):.2f} GiB weights + "
                    f"{all_kv_bytes / float(1024**3):.2f} GiB KV cache on GPU, exceeding "
                    f"available GPU budget {gpu_total_budget / float(1024**3):.2f} GiB.",
                    code="oom",
                    facts={
                        "cpu_moe": cpu_moe,
                        "est_gpu_weight_gib": round(est_gpu_weight_bytes / float(1024**3), 3),
                        "kv_est_gib": round(all_kv_bytes / float(1024**3), 3),
                        "gpu_total_budget_gib": round(gpu_total_budget / float(1024**3), 3),
                    },
                )
            chosen_ngl = 999
            flags.extend(["--n-cpu-moe", str(n_off), "-ngl", "999"])
    elif (not has_budget) or (total_weight_bytes + all_kv_bytes <= gpu_total_budget):
        chosen_ngl = 999
        est_gpu_weight_bytes = total_weight_bytes
        gpu_kv_bytes = all_kv_bytes
        flags.extend(["-ngl", "999"])
    elif is_moe and "--cpu-moe" in supported:
        uses_cpu_offload = True
        base_dense = non_layer_bytes + total_dense_bytes
        if base_dense + all_kv_bytes <= gpu_total_budget:
            # Place as many trailing MoE layers on GPU as fit cleanly inside remaining budget.
            # llama-server's `--n-cpu-moe N` keeps layers 0..N-1 MoE on CPU and N..n_layers-1 on GPU.
            rem = gpu_total_budget - base_dense - all_kv_bytes
            gpu_moe_layers = 0
            gpu_moe_bytes = 0
            for lidx in range(n_layers - 1, -1, -1):
                mb = moe_by_layer.get(lidx, 0)
                if gpu_moe_bytes + mb <= rem:
                    gpu_moe_bytes += mb
                    gpu_moe_layers += 1
                else:
                    break
            n_cpu_moe = max(0, n_layers - gpu_moe_layers)
            chosen_ngl = 999
            gpu_kv_bytes = all_kv_bytes
            if n_cpu_moe >= n_layers or "--n-cpu-moe" not in supported:
                chosen_cpu_moe = True
                est_gpu_weight_bytes = base_dense
                flags.extend(["--cpu-moe", "-ngl", "999"])
            elif n_cpu_moe == 0:
                chosen_cpu_moe = 0
                uses_cpu_offload = False
                est_gpu_weight_bytes = total_weight_bytes
                flags.extend(["-ngl", "999"])
            else:
                chosen_cpu_moe = n_cpu_moe
                est_gpu_weight_bytes = base_dense + gpu_moe_bytes
                flags.extend(["--n-cpu-moe", str(n_cpu_moe), "-ngl", "999"])
        else:
            chosen_cpu_moe = True
            chosen_ngl, est_gpu_weight_bytes, gpu_kv_bytes = _fit_trailing_layers(dense_by_layer)
            flags.extend(["--cpu-moe", "-ngl", str(chosen_ngl)])
    else:
        uses_cpu_offload = True
        combined_by_layer = {
            lidx: dense_by_layer.get(lidx, 0) + moe_by_layer.get(lidx, 0)
            for lidx in range(n_layers)
        }
        chosen_ngl, est_gpu_weight_bytes, gpu_kv_bytes = _fit_trailing_layers(combined_by_layer)
        flags.extend(["-ngl", str(chosen_ngl)])

    if "--fit" in supported and (eff_limit_gb is not None or uses_cpu_offload):
        flags.extend(["--fit", "off"])
    if uses_cpu_offload:
        if "--load-mode" in supported:
            flags.extend(["--load-mode", "none"])
        elif "--no-mmap" in supported:
            flags.append("--no-mmap")

    cpu_threads = _default_llama_cpu_threads() if uses_cpu_offload else None
    runtime_overhead_bytes = cuda_scratch_bytes + gpu_kv_bytes
    target_weight_bytes = (
        max(0, gpu_total_budget - gpu_kv_bytes) if has_budget else total_weight_bytes
    )
    gpu_layer_count = n_layers if chosen_ngl >= n_layers else max(0, chosen_ngl)
    gpu_attn_layers = sum(
        1 for lidx in range(n_layers - gpu_layer_count, n_layers) if kv_by_layer.get(lidx, 0) > 0
    )

    return {
        "flags": flags,
        "architecture": arch,
        "is_moe": is_moe,
        "n_layers": n_layers,
        "gpu_attn_layers": gpu_attn_layers,
        "total_attn_layers": sum(1 for v in kv_by_layer.values() if v > 0),
        "shard_count": len(shards),
        "cpu_moe": chosen_cpu_moe,
        "ngl": chosen_ngl,
        "uses_cpu_offload": uses_cpu_offload,
        "cpu_threads": cpu_threads,
        "kv_est_gib": round(gpu_kv_bytes / float(1024**3), 3),
        "total_kv_est_gib": round(all_kv_bytes / float(1024**3), 3),
        "runtime_overhead_gib": round(runtime_overhead_bytes / float(1024**3), 3),
        "est_gpu_weight_gib": round(est_gpu_weight_bytes / float(1024**3), 3),
        "total_weight_gib": round(total_weight_bytes / float(1024**3), 3),
        "target_weight_gib": round(target_weight_bytes / float(1024**3), 3),
    }


def build_llama_server_rollout_cmd(
    server_bin: Path,
    model_file: str | Path,
    *,
    port: int,
    context: int,
    parallel: int = 1,
    lora_gguf: str | Path | None = None,
    kv_quant: str | None = None,
    offload_flags: Sequence[str] = (),
    threads: int | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build a loopback-only single-GPU ``llama-server`` launch command for GRPO rollouts."""
    shards = resolve_complete_gguf_shards(model_file, check_header=True)
    supported = _llama_server_supported_flags(server_bin)
    cmd = [
        str(server_bin),
        "-m",
        str(shards[0]),
        "--host",
        "127.0.0.1",
        "--port",
        str(int(port)),
        "-c",
        str(max(256, int(context))),
        "-np",
        str(max(1, int(parallel))),
    ]
    if "--no-webui" in supported:
        cmd.append("--no-webui")
    user_flag_names = {str(a).split("=", 1)[0] for a in (*offload_flags, *extra_args)}
    if not ({"-sm", "--split-mode"} & user_flag_names):
        if "-sm" in supported:
            cmd.extend(["-sm", "none"])
        elif "--split-mode" in supported:
            cmd.extend(["--split-mode", "none"])
    if not ({"-mg", "--main-gpu"} & user_flag_names) and "--main-gpu" in supported:
        cmd.extend(["--main-gpu", "0"])
    if offload_flags:
        cmd.extend(str(f) for f in offload_flags)
    if (
        threads is not None
        and int(threads) > 0
        and "-t" not in user_flag_names
        and "--threads" not in user_flag_names
    ):
        cmd.extend(["-t", str(int(threads))])
    if kv_quant is not None:
        norm_kv = str(_normalize_kv_quant("gguf", kv_quant))
        cmd.extend(["-ctk", norm_kv, "-ctv", norm_kv, "-fa", "on"])
    if lora_gguf is not None:
        lora_path = Path(os.path.abspath(os.path.expanduser(str(lora_gguf))))
        if not lora_path.is_file():
            raise ActuatorRefusal(
                f"LoRA GGUF adapter not found at {lora_path}.",
                code="incompatible_block",
                facts={"lora_gguf": str(lora_path)},
            )
        cmd.extend(["--lora", str(lora_path)])
    if extra_args:
        cmd.extend(str(a) for a in extra_args)
    return cmd


def parse_llama_server_completion_logprobs(
    resp: Mapping[str, Any],
) -> tuple[list[int], list[float], str, str]:
    """Strictly parse sampled token IDs and post-sampling log-probabilities from ``llama-server``.

    Designed for ``/completion`` requests carrying ``"return_tokens": true, "n_probs": 1,
    "post_sampling_probs": true, "samplers": ["temperature"]``:
    - Reads the **sampled token's** own entry ``completion_probabilities[i]`` (NEVER
      ``top_probs[0]`` / ``top_logprobs[0]``, which is the argmax token rather than the sampled
      token).
    - Strictly rejects impossible probabilities (``prob <= 0``, ``prob > 1 + 1e-5``, non-finite)
      instead of fabricating finite fallback values.
    - Enforces exact 1:1 token-ID, length, empty-payload consistency, and finiteness alignment,
      keeping the sampled EOS token and its logprob intact for off-policy GRPO IS.
    """
    raw_tokens = resp.get("tokens")
    if not isinstance(raw_tokens, list):
        raise RuntimeError(
            "llama-server /completion response omitted 'tokens'; refusing to re-encode text for "
            "off-policy GRPO importance sampling."
        )
    token_ids: list[int] = []
    for idx, tid in enumerate(raw_tokens):
        if isinstance(tid, bool) or not isinstance(tid, int):
            raise RuntimeError(
                f"llama-server returned non-integer token ID at index {idx}: {tid!r}."
            )
        token_ids.append(int(tid))

    raw_cprobs = resp.get("completion_probabilities")
    if not token_ids:
        if not isinstance(raw_cprobs, list):
            raise RuntimeError(
                "llama-server /completion response omitted 'completion_probabilities' for 0 "
                "tokens; refusing unverified empty rollout."
            )
        if raw_cprobs:
            raise RuntimeError(
                f"llama-server returned {len(raw_cprobs)} completion_probabilities for 0 tokens."
            )
        raw_content = resp.get("content")
        if raw_content is not None and not isinstance(raw_content, str):
            raise RuntimeError(
                f"llama-server returned non-string 'content' for 0 tokens: {raw_content!r}."
            )
        if raw_content:
            raise RuntimeError(
                "llama-server returned non-empty 'content' for 0 sampled tokens; "
                "refusing misaligned rollout."
            )
        stop_raw = str(resp.get("stop_type") or "").strip().lower()
        finish = "length" if stop_raw == "limit" else ("stop" if stop_raw in ("eos", "word") else stop_raw)
        return [], [], "", finish

    if not isinstance(raw_cprobs, list):
        raise RuntimeError(
            "llama-server /completion response omitted 'completion_probabilities'; refusing to "
            "train GRPO without exact sampling_per_token_logps."
        )
    if len(raw_cprobs) != len(token_ids):
        raise RuntimeError(
            f"llama-server returned {len(raw_cprobs)} completion_probabilities for "
            f"{len(token_ids)} sampled tokens; refusing misaligned off-policy rollout."
        )

    logprobs: list[float] = []
    for idx, (tid, entry) in enumerate(zip(token_ids, raw_cprobs, strict=True)):
        if not isinstance(entry, Mapping):
            raise RuntimeError(
                f"llama-server completion_probabilities[{idx}] is not a JSON object: {entry!r}."
            )
        entry_id = entry.get("id")
        if isinstance(entry_id, bool) or not isinstance(entry_id, int):
            raise RuntimeError(
                f"llama-server completion_probabilities[{idx}] missing integer 'id': {entry!r}."
            )
        if int(entry_id) != tid:
            raise RuntimeError(
                f"llama-server completion_probabilities[{idx}].id ({entry_id}) disagrees with "
                f"tokens[{idx}] ({tid}); refusing misaligned sampling_per_token_logps."
            )
        if "prob" in entry and entry["prob"] is not None:
            raw_prob = entry["prob"]
            if isinstance(raw_prob, bool) or not isinstance(raw_prob, (int, float)):
                raise RuntimeError(
                    f"llama-server completion_probabilities[{idx}].prob is non-numeric: {raw_prob!r}."
                )
            p_val = float(raw_prob)
            if not math.isfinite(p_val) or p_val <= 0.0 or p_val > 1.0 + 1e-5:
                raise RuntimeError(
                    f"llama-server completion_probabilities[{idx}].prob out of valid range "
                    f"(0, 1]: {p_val!r}."
                )
            lp = math.log(min(p_val, 1.0))
        elif "logprob" in entry and entry["logprob"] is not None:
            raw_lp = entry["logprob"]
            if isinstance(raw_lp, bool) or not isinstance(raw_lp, (int, float)):
                raise RuntimeError(
                    f"llama-server completion_probabilities[{idx}].logprob is non-numeric: {raw_lp!r}."
                )
            lp = float(raw_lp)
            if not math.isfinite(lp) or lp > 1e-5:
                raise RuntimeError(
                    f"llama-server completion_probabilities[{idx}].logprob invalid: {lp!r}."
                )
            lp = min(0.0, lp)
        else:
            raise RuntimeError(
                f"llama-server completion_probabilities[{idx}] missing sampled 'prob'/'logprob' "
                f"(refusing to read top_probs[0]/top_logprobs[0]): {entry!r}."
            )
        if not math.isfinite(lp):
            raise RuntimeError(
                f"llama-server produced non-finite logprob at index {idx}: {lp!r}."
            )
        logprobs.append(lp)

    content = str(resp.get("content") or "")
    stop_raw = str(resp.get("stop_type") or "").strip().lower()
    if stop_raw == "limit":
        finish_reason = "length"
    elif stop_raw in ("eos", "word"):
        finish_reason = "stop"
    else:
        finish_reason = stop_raw
    return token_ids, logprobs, content, finish_reason


def _tokenize_ids(
    tokenizer_bin: Path, model: Path, corpus: Path, log: Path | None, cwd: Path
) -> list[int] | None:
    """Tokenize ``corpus`` with ``llama-tokenize --ids --no-bos [--no-escape]`` and return IDs."""
    import shlex
    from actuator.compress import vocab_trim

    use_no_escape = vocab_trim._supports_no_escape_flag(tokenizer_bin)

    def _run_tok(with_no_escape: bool) -> subprocess.CompletedProcess[str]:
        cmd = [str(tokenizer_bin), "-m", str(model), "-f", str(corpus), "--ids", "--no-bos"]
        if with_no_escape:
            cmd.append("--no-escape")
        done_proc = subprocess.run(
            cmd, capture_output=True, text=True, errors="replace", check=False, cwd=cwd
        )
        if log is not None:
            with log.open("a", encoding="utf-8") as stream:
                stream.write(f"$ {shlex.join(cmd)}\n{done_proc.stderr}")
        return done_proc

    done = _run_tok(use_no_escape)
    if done.returncode != 0 and use_no_escape:
        err_low = (done.stderr or "").lower()
        if "--no-escape" in err_low and ("invalid" in err_low or "unknown" in err_low):
            vocab_trim._LLAMA_TOKENIZE_NO_ESCAPE_SUPPORT[str(tokenizer_bin)] = False
            done = _run_tok(False)
    if done.returncode != 0:
        return None
    raw = done.stdout.strip()
    start, end = raw.rfind("["), raw.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(raw[start : end + 1])
    except ValueError:
        return None
    if not isinstance(parsed, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in parsed
    ):
        return None
    return parsed


def _short_chunks(text: str, max_chars: int = 512) -> list[str]:
    """Split ``text`` into short line-aligned chunks so pure-Python BPE fallback stays fast."""
    chunks: list[str] = []
    for line in text.splitlines():
        if not line:
            continue
        if len(line) <= max_chars:
            chunks.append(line)
            continue
        for pos in range(0, len(line), max_chars):
            chunks.append(line[pos : pos + max_chars])
    return chunks


def _vocab_trim_coverage(
    *,
    untrimmed_base: Path,
    trimmed_base: Path,
    corpus: Path,
    text: str,
    kept_token_ids: Sequence[int],
    tools_dir: Path | None,
    log: Path | None,
    cwd: Path,
) -> dict[str, Any]:
    """Measure unseen-row token coverage, dropped-token rate, and token inflation from trimming."""
    keep_set = {int(tid) for tid in kept_token_ids}
    exe = ".exe" if os.name == "nt" else ""
    tokenize_bin: Path | None = None
    from actuator.compress import vocab_trim

    tok_meta = vocab_trim.read_gguf_tokenizer(untrimmed_base)
    family = vocab_trim.tokenizer_family(tok_meta, untrimmed_base)
    model_low = tok_meta.model.strip().lower()

    if tools_dir is not None:
        for cand in (tools_dir / "bin" / f"llama-tokenize{exe}", tools_dir / f"llama-tokenize{exe}"):
            if cand.is_file():
                tokenize_bin = cand
                break
    if tokenize_bin is None:
        from actuator.actuators._gguf_tools import locate_tools

        cand = (locate_tools(need_perplexity=True) / "bin" / f"llama-tokenize{exe}").absolute()
        if cand.is_file():
            tokenize_bin = cand
    if tokenize_bin is None:
        on_path = shutil.which(f"llama-tokenize{exe}") or shutil.which("llama-tokenize")
        if on_path:
            tokenize_bin = Path(on_path)

    if tokenize_bin is not None:
        orig_ids = _tokenize_ids(tokenize_bin, untrimmed_base, corpus, log, cwd)
        trimmed_ids = _tokenize_ids(tokenize_bin, trimmed_base, corpus, log, cwd)
        if orig_ids and trimmed_ids is not None:
            before = len(orig_ids)
            after = len(trimmed_ids)
            dropped_occ = sum(1 for tid in orig_ids if tid not in keep_set)
            unique_before = set(orig_ids)
            unique_dropped = sum(1 for tid in unique_before if tid not in keep_set)
            return {
                "unseen_tokens_before": before,
                "unseen_tokens_after": after,
                "unseen_dropped_tokens": dropped_occ,
                "unseen_dropped_token_rate": round(dropped_occ / before, 6),
                "unseen_token_coverage": round((before - dropped_occ) / before, 6),
                "unseen_token_inflation": round(after / before, 6),
                "unseen_unique_tokens_before": len(unique_before),
                "unseen_unique_tokens_dropped": unique_dropped,
                "coverage_method": "llama-tokenize",
                "tokenizer_family": family,
            }

    if model_low not in ("gpt2", "bpe"):
        return {
            "coverage_method": "unavailable",
            "tokenizer_family": family,
            "coverage_note": (
                f"llama-tokenize is required to measure unseen token coverage for "
                f"{tok_meta.model!r} ({family}) GGUFs."
            ),
        }

    chunks = _short_chunks(text)
    orig_counts = vocab_trim.count_tokens_from_texts(untrimmed_base, chunks)
    trimmed_counts = vocab_trim.count_tokens_from_texts(trimmed_base, chunks)
    before = sum(orig_counts.values())
    if before <= 0:
        return {}
    after = sum(trimmed_counts.values())
    dropped_occ = sum(count for tid, count in orig_counts.items() if tid not in keep_set)
    unique_dropped = sum(1 for tid in orig_counts if tid not in keep_set)
    return {
        "unseen_tokens_before": before,
        "unseen_tokens_after": after,
        "unseen_dropped_tokens": dropped_occ,
        "unseen_dropped_token_rate": round(dropped_occ / before, 6),
        "unseen_token_coverage": round((before - dropped_occ) / before, 6),
        "unseen_token_inflation": round(after / before, 6),
        "unseen_unique_tokens_before": len(orig_counts),
        "unseen_unique_tokens_dropped": unique_dropped,
        "coverage_method": "vocab_trim_bpe",
        "tokenizer_family": family,
    }


def _unwrap_reference_dir(path: Path) -> Path:
    """Resolve a run, merge, abliterate, or ``actuator convert`` directory to its kept model
    folder (matching :func:`actuator.eval.cli._resolve_artifact`)."""
    if (
        path.is_dir()
        and not (path / "config.json").is_file()
        and not (path / "adapter_config.json").is_file()
    ):
        found = kept_model(path)
        if found is not None:
            return found[0]
    return path


def judge_export(
    run_dir: str | Path | None,
    files: Sequence[str | Path],
    *,
    base: Path | None = None,
    speed: bool = True,
    verbose: bool = True,
    tools_dir: Path | None = None,
    log: Path | None = None,
    data_file: str | Path | None = None,
    calibration_file: str | Path | None = None,
    kv_quant: str | None = None,
    context: int = CONTEXT,
    cpu_moe: int | None = None,
    rollout_prompts: Sequence[str] | None = None,
    rollout_tokens: int = 32,
    max_rollout_prompts: int = 16,
    rollout_check: bool = False,
    allocation: Mapping[str, Any] | None = None,
    reference_model: str | Path | None = None,
    out_dir: str | Path | None = None,
    base_given: bool = False,
    vocab_trim: Mapping[str, Any] | None = None,
    untrimmed_base: Path | None = None,
    kept_token_ids: Sequence[int] | None = None,
    prune_experts: Mapping[str, Any] | None = None,
    run_kld: bool = True,
    long_context: bool = False,
    long_context_lengths: Sequence[int] | None = None,
    needles_per_length: int = 3,
    agent_eval: bool = False,
    agent_envs: Sequence[str] | None = None,
    max_agent_tasks: int | None = None,
) -> dict[str, Any]:
    """Judge each quantized GGUF in ``files`` against the 16-bit reference on unseen rows, and
    write ``quantized.json`` (with its ``.sha256`` digest) beside the files or into ``out_dir``.

    Preserves the original ``judge_export(run_dir, files, *, base, speed, verbose, tools_dir,
    log)`` contract while adding optional external ``data_file``, ``calibration_file`` overlap
    refusal, ``kv_quant`` / ``cpu_moe`` flags, safe ``context`` capping (``<= 2048`` for
    ``llama-perplexity``), optional greedy rollout ``divergence_at_32`` + EOS/loop ``sanity``,
    runtime-native ``long_context_recall`` (via ``llama-server``), paired ``agent_verdict``,
    and ``allocation`` metadata recording.
    """
    from actuator.actuators._gguf_tools import locate_tools
    from actuator.eval import quantized_longctx

    # Absolute, since the tools run in a folder of their own (_run).
    run_path = None if run_dir is None else Path(run_dir).absolute()
    quantized = [Path(file).absolute() for file in files]
    base = None if base is None else Path(base).absolute()
    untrimmed_base = None if untrimmed_base is None else Path(untrimmed_base).absolute()
    tools_dir = None if tools_dir is None else Path(tools_dir).absolute()
    if not quantized:
        raise ActuatorRefusal(f"{_NOT_COMPARED}: no file was given.")
    eval_context = _safe_eval_context(context)
    norm_kv = _normalize_kv_quant("gguf", kv_quant)
    kv_str = str(norm_kv) if norm_kv is not None else None
    if cpu_moe is not None and (not isinstance(cpu_moe, int) or isinstance(cpu_moe, bool) or cpu_moe < 0):
        raise ActuatorRefusal(f"{_NOT_COMPARED}: cpu_moe must be a non-negative integer, got {cpu_moe!r}.")

    resolved_lc_lengths: tuple[int, ...] | None = None
    if long_context:
        resolved_lc_lengths = quantized_longctx.resolve_long_context_lengths(
            long_context_lengths, max_context=int(context)
        )
    resolved_agent_envs: tuple[str, ...] | None = None
    if agent_eval:
        resolved_agent_envs = quantized_longctx.resolve_agent_envs(agent_envs)

    out = Path(out_dir).absolute() if out_dir is not None else quantized[0].parent
    out.mkdir(parents=True, exist_ok=True)
    if reference_model is not None:
        model = _unwrap_reference_dir(Path(reference_model).expanduser().absolute())
    elif run_path is not None:
        model = run_path / "export-native"
    else:
        model = None
    run_name = run_path.resolve().name if run_path is not None else None

    if base is None and model is None:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: pass either base (a 16-bit GGUF), reference_model (a 16-bit HF "
            f"directory), or run_dir."
        )
    converter: Path | None = None
    if base is None:
        conv_root = (
            tools_dir
            if tools_dir is not None and (tools_dir / "convert" / "convert_hf_to_gguf.py").is_file()
            else locate_tools(need_converter=True)
        )
        converter = (conv_root / "convert" / "convert_hf_to_gguf.py").absolute()
        if not converter.is_file():
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: llama.cpp's GGUF converter, which makes the full-size model to "
                f"compare with, is not installed beside this Actuator (looked for {converter})."
            )
        if model is not None:
            refuse_dropped_output(model, f"{_NOT_COMPARED}.")
    perplexity = _tool("llama-perplexity", tools_dir=tools_dir) if run_kld else None
    bench = _tool("llama-bench", tools_dir=tools_dir) if (run_kld and speed) else None
    need_server = (run_kld and rollout_check) or long_context or agent_eval
    server_bin = _tool("llama-server", tools_dir=tools_dir) if need_server else None

    row_objs: list[dict[str, Any]] = []
    text = ""
    rows = 0
    if run_kld:
        if data_file is None and calibration_file is None and not rollout_check and run_path is not None:
            text, rows = _text(run_path)
        else:
            row_objs, text, _, _ = _load_eval_rows(run_path, data_file, calibration_file)
            rows = len(row_objs)

    active_prompts: list[str | list[dict[str, Any]]] = []
    template_kwargs: dict[str, Any] | None = None
    if run_kld and rollout_check:
        chosen: list[str | list[dict[str, Any]]] = (
            [str(p) for p in rollout_prompts]
            if rollout_prompts is not None
            else [_rollout_question(row) for row in row_objs]
        )
        active_prompts = [p for p in chosen if (p.strip() if isinstance(p, str) else p)][
            : max(1, int(max_rollout_prompts))
        ]
        if any(not isinstance(p, str) for p in active_prompts):
            thinking = _rollout_thinking(model, row_objs)
            template_kwargs = {"enable_thinking": thinking} if thinking is not None else None

    ref_cal_texts: list[str] = []
    if vocab_trim is not None and kept_token_ids is not None:
        if text.strip():
            ref_cal_texts = _short_chunks(text)[:64] or [text]
        if not ref_cal_texts and active_prompts:
            for prompt_item in active_prompts:
                if isinstance(prompt_item, str) and prompt_item.strip():
                    ref_cal_texts.append(prompt_item)
                elif isinstance(prompt_item, list):
                    joined = "\n".join(
                        str(msg.get("content") or "")
                        for msg in prompt_item
                        if isinstance(msg, Mapping) and msg.get("content")
                    ).strip()
                    if joined:
                        ref_cal_texts.append(joined)
                if len(ref_cal_texts) >= 64:
                    break
        if not ref_cal_texts and calibration_file is not None:
            cal_path = Path(calibration_file).expanduser()
            if cal_path.is_file():
                try:
                    ref_cal_texts = _short_chunks(
                        cal_path.read_text(encoding="utf-8", errors="replace")
                    )[:64]
                except OSError:
                    pass
        if not ref_cal_texts:
            ref_cal_texts = ["The quick brown fox jumps over the lazy dog. 0123456789"]

    judged = []
    long_context_doc: dict[str, Any] | None = None
    agent_verdict_doc: dict[str, Any] | None = None
    # Beside the files, on their disk: a 16-bit file made here is as large as the model.
    with tempfile.TemporaryDirectory(
        prefix=".actuator-judge-", dir=out, ignore_cleanup_errors=True
    ) as work:
        corpus, logits = (Path(work) / name for name in ("unseen.txt", "base.kld"))
        started = Path(work) / "tools"  # where every tool starts: empty, and only this one's
        started.mkdir()
        if base is None:
            assert model is not None and converter is not None
            base = Path(work) / "16-bit.gguf"
            use_no_mtp = _needs_no_mtp(model)
            made = (
                f"{converter.name} --outtype auto"
                f"{' --no-mtp' if use_no_mtp else ''} (deleted after judging)"
            )
            if verbose:
                print(f"  converting {model} to a 16-bit GGUF to judge against", flush=True)
            convert_cmd = [
                sys.executable,
                "-B",
                str(converter),
                str(model),
                "--outfile",
                str(base),
                "--outtype",
                "auto",
            ]
            if use_no_mtp:
                convert_cmd.append("--no-mtp")
            _run(
                convert_cmd,
                log,
                started,
            )
            _strip_zero_qwen35_output_biases(base)
            if vocab_trim is not None and kept_token_ids is not None:
                from actuator.compress import vocab_trim as _vt_mod

                untrimmed_base = base
                trimmed_ref = Path(work) / "16-bit-trimmed.gguf"
                _vt_mod.trim_gguf_vocab(
                    untrimmed_base,
                    trimmed_ref,
                    kept_token_ids,
                    calibration_texts=ref_cal_texts,
                    tools_dir=tools_dir,
                )
                base = trimmed_ref
                orig_v = vocab_trim.get("original_vocab_size")
                new_v = vocab_trim.get("trimmed_vocab_size")
                if isinstance(orig_v, int) and isinstance(new_v, int):
                    made = (
                        f"{base.name}, vocabulary-trimmed 16-bit GGUF "
                        f"({new_v:,} of {orig_v:,} tokens; KLD measures quantization error "
                        f"within the reduced vocabulary only)"
                    )
                else:
                    made = (
                        f"{base.name}, vocabulary-trimmed 16-bit GGUF "
                        "(KLD measures quantization error within the reduced vocabulary only)"
                    )
        elif vocab_trim is not None:
            if kept_token_ids is not None and untrimmed_base is None:
                from actuator.compress import vocab_trim as _vt_mod

                base_tok = _vt_mod.read_gguf_tokenizer(base)
                if len(base_tok.tokens) > len(kept_token_ids):
                    untrimmed_base = base
                    trimmed_ref = Path(work) / "16-bit-trimmed.gguf"
                    _vt_mod.trim_gguf_vocab(
                        untrimmed_base,
                        trimmed_ref,
                        kept_token_ids,
                        calibration_texts=ref_cal_texts,
                        tools_dir=tools_dir,
                    )
                    base = trimmed_ref
            orig_v = vocab_trim.get("original_vocab_size")
            new_v = vocab_trim.get("trimmed_vocab_size")
            base_kind = (
                "vocabulary-trimmed unpruned 16-bit GGUF"
                if prune_experts is not None
                else "vocabulary-trimmed 16-bit GGUF"
            )
            scope_note = (
                "KLD measures combined expert-pruning and quantization error within the reduced "
                "vocabulary only"
                if prune_experts is not None
                else "KLD measures quantization error within the reduced vocabulary only"
            )
            if isinstance(orig_v, int) and isinstance(new_v, int):
                made = f"{base.name}, the {base_kind} ({new_v:,} of {orig_v:,} tokens; {scope_note})"
            else:
                made = f"{base.name}, the {base_kind} ({scope_note})"
        elif prune_experts is not None:
            made = (
                f"{base.name}, the unpruned 16-bit GGUF actuator export converted "
                "(KLD measures combined MoE expert-pruning and quantization error)"
            )
        else:
            # The export's own conversion, or a file a person gave as the
            # reference (``base_given``, judge_artifact) is named as that.
            made = (
                f"{base.name}, the 16-bit GGUF reference"
                if base_given
                else f"{base.name}, the 16-bit GGUF actuator export converted"
            )
        corpus.write_text(text, encoding="utf-8")
        vocab_trim_doc: dict[str, Any] | None = None
        if vocab_trim is not None:
            vocab_trim_doc = dict(vocab_trim)
            vocab_trim_doc["kld_scope"] = "reduced_vocabulary_only"
            vocab_trim_doc["caveat"] = (
                "KLD and top-token agreement are measured against a vocabulary-trimmed 16-bit "
                "reference over the reduced vocabulary only. They capture quantization error on "
                "kept tokens, not the quality loss from dropping vocabulary tokens: removed "
                "tokens cannot be produced on off-domain text and are split into subwords or bytes."
            )
            if untrimmed_base is not None and kept_token_ids is not None:
                vocab_trim_doc.update(
                    _vocab_trim_coverage(
                        untrimmed_base=untrimmed_base,
                        trimmed_base=base,
                        corpus=corpus,
                        text=text,
                        kept_token_ids=kept_token_ids,
                        tools_dir=tools_dir,
                        log=log,
                        cwd=started,
                    )
                )
        prune_experts_doc: dict[str, Any] | None = None
        if prune_experts is not None:
            prune_experts_doc = dict(prune_experts)
            prune_experts_doc["kld_scope"] = (
                "reduced_vocabulary_only_against_unpruned_16bit"
                if vocab_trim_doc is not None
                else "combined_pruning_and_quantization_against_unpruned_16bit"
            )
            prune_experts_doc["caveat"] = (
                "File KLD and top-token agreement are measured against the unpruned 16-bit "
                "reference, so they include both MoE expert-pruning loss and quantization loss"
                + (
                    " (within the reduced vocabulary only)."
                    if vocab_trim_doc is not None
                    else "."
                )
                + " structural_verdict records the standalone 16-bit expert-pruning KLD."
            )
        reference = _identity(base, format_name="gguf")
        if run_kld:
            assert perplexity is not None
            saved = "\n".join(
                _run(
                    [
                        str(perplexity),
                        "-m",
                        str(base),
                        "-f",
                        str(corpus),
                        "-c",
                        str(eval_context),
                        "--kl-divergence-base",
                        str(logits),
                    ],
                    log,
                    started,
                )
            )
            short = _SHORT.search(saved)
            if short or not logits.is_file() or logits.stat().st_size <= _HEADER:
                need, have = (int(short.group(1)), int(short.group(2))) if short else (2 * eval_context, 0)
                held = f"{rows} example{'s' if rows != 1 else ''}"
                # A run's held-back examples are named as such; rows given by file by that file.
                source, holders = (
                    ("the examples the run held back", f"its {held}")
                    if data_file is None
                    else ("evaluation examples", f"the {held} in {Path(data_file).name}")
                )
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: that needs at least {need:,} tokens of {source}, and "
                    f"{holders} hold "
                    + (f"only {have:,}." if short else f"fewer; {_where(log)}."),
                    facts={"rows": rows, "tokens": have if short else None, "needed": need},
                )

            ref_rollout_seqs: list[list[int]] = []
            ref_rollout_texts: list[str] = []
            ref_rollout_eos: list[bool] = []
            if rollout_check and active_prompts and server_bin is not None:
                if verbose:
                    print(
                        f"  running {len(active_prompts)} greedy rollout(s) on 16-bit reference (llama-server)",
                        flush=True,
                    )
                ref_rollout_seqs, ref_rollout_texts, ref_rollout_eos = _gguf_rollouts(
                    server_bin,
                    base,
                    active_prompts,
                    rollout_tokens=rollout_tokens,
                    eval_context=eval_context,
                    kv_quant=None,
                    cpu_moe=None,
                    log=log,
                    cwd=started,
                    template_kwargs=template_kwargs,
                )

            quant_extra = _gguf_kv_and_moe_flags(kv_str, cpu_moe)
            for path in quantized:
                artifact = _identity(path, format_name="gguf")
                if verbose:
                    print(f"  judging {path.name} (llama-perplexity)", flush=True)
                # The same -c as the pass that saved the logits: without it llama-perplexity keeps its
                # default 512-token window, splits its 2048-token context into 4 sequences of 512
                # (perplexity.cpp:2011-2015), and then decodes a saved window longer than 512 into
                # one of them, which fails ("failed to find a memory slot", kl_divergence,
                # perplexity.cpp:1722-1731).
                output = "\n".join(
                    _run(
                        [
                            str(perplexity),
                            "-m",
                            str(path),
                            "-c",
                            str(eval_context),
                            "--kl-divergence-base",
                            str(logits),
                            "--kl-divergence",
                            *quant_extra,
                        ],
                        log,
                        started,
                    )
                )
                found = {key: pattern.search(output) for key, pattern in _STATISTICS.items()}
                if not all(found[key] for key in _REQUIRED):
                    raise ActuatorRefusal(
                        f"{_NOT_COMPARED}: llama.cpp's llama-perplexity printed no comparison for "
                        f"{path.name}; {_where(log)}."
                    )
                named = _NAMED.match(path.name)
                agreement_spread = _recorded(found["top_token_agreement_stderr"])
                kld_mean_val = float(found["kld_mean"].group(1))
                delta_ppl_val = float(found["delta_ppl"].group(1))
                top_agr_val = float(found["top_token_agreement"].group(1)) / 100.0
                kld_stderr_val = _recorded(found["kld_stderr"])
                kld_max_val = _recorded(found["kld_max"])
                top_agr_stderr_val = agreement_spread / 100.0 if agreement_spread is not None else None
                required_vals = (kld_mean_val, delta_ppl_val, top_agr_val)
                optional_vals = tuple(
                    v for v in (kld_stderr_val, kld_max_val, top_agr_stderr_val) if v is not None
                )
                if not all(math.isfinite(v) for v in (*required_vals, *optional_vals)):
                    raise ActuatorRefusal(
                        f"{_NOT_COMPARED}: llama.cpp's llama-perplexity produced non-finite metrics "
                        f"for {path.name}; {_where(log)}.",
                        code="runtime_failed",
                        facts={"runtime": "gguf", "file": path.name},
                    )
                entry: dict[str, Any] = {
                    "file": path.name,
                    "artifact": artifact,
                    "type": named.group(1) if named else None,
                    "kld_mean": kld_mean_val,
                    "kld_stderr": kld_stderr_val,
                    "kld_max": kld_max_val,
                    "delta_ppl": delta_ppl_val,
                    "top_token_agreement": top_agr_val,
                    "top_token_agreement_stderr": top_agr_stderr_val,
                    "rows": rows,
                }
                if vocab_trim_doc is not None:
                    entry["kld_scope"] = "reduced_vocabulary_only"
                elif prune_experts_doc is not None:
                    entry["kld_scope"] = "combined_pruning_and_quantization_against_unpruned_16bit"
                if bench is not None:
                    measured = _speed(bench, path, log, started, kv_quant=kv_str, cpu_moe=cpu_moe)
                    entry.update(
                        {
                            "prompt_tokens_per_second": measured["prompt_tokens_per_second"],
                            "generated_tokens_per_second": measured["generated_tokens_per_second"],
                        }
                    )
                    if measured["measured_on"] is not None:
                        entry["measured_on"] = measured["measured_on"]
                    if entry["type"] is None and measured["type"]:
                        entry["type"] = measured["type"]
                if rollout_check and active_prompts and server_bin is not None:
                    if verbose:
                        print(
                            f"  running {len(active_prompts)} greedy rollout(s) on {path.name} (llama-server)",
                            flush=True,
                        )
                    q_seqs, q_texts, q_eos = _gguf_rollouts(
                        server_bin,
                        path,
                        active_prompts,
                        rollout_tokens=rollout_tokens,
                        eval_context=eval_context,
                        kv_quant=kv_str,
                        cpu_moe=cpu_moe,
                        log=log,
                        cwd=started,
                        template_kwargs=template_kwargs,
                    )
                    entry["divergence_at_32"] = compute_rollout_divergence(
                        ref_rollout_seqs, q_seqs, rollout_tokens=rollout_tokens
                    )
                    entry["sanity"] = evaluate_rollout_sanity(
                        ref_rollout_texts,
                        q_texts,
                        eos_ref=ref_rollout_eos,
                        eos_quant=q_eos,
                        rollout_tokens=rollout_tokens,
                    )
                judged.append(entry)
        else:
            for path in quantized:
                named = _NAMED.match(path.name)
                judged.append(
                    {
                        "file": path.name,
                        "artifact": _identity(path, format_name="gguf"),
                        "type": named.group(1) if named else None,
                    }
                )

        if long_context:
            long_context_doc = quantized_longctx.evaluate_long_context_recall(
                quantized[0],
                runtime="gguf",
                reference_path=base,
                long_context_lengths=resolved_lc_lengths,
                needles_per_length=needles_per_length,
                context=int(context),
                kv_quant=kv_str,
                cpu_moe=cpu_moe,
                tools_dir=tools_dir,
                log=log,
                out_dir=out,
                verbose=verbose,
            )
        if agent_eval:
            agent_verdict_doc = quantized_longctx.evaluate_agent_verdict(
                quantized[0],
                reference_path=base,
                runtime="gguf",
                agent_envs=resolved_agent_envs,
                max_tasks_per_env=max_agent_tasks,
                context=int(context),
                kv_quant=kv_str,
                cpu_moe=cpu_moe,
                tools_dir=tools_dir,
                log=log,
                out_dir=out,
                verbose=verbose,
            )

    ref_label = (
        f"{run_name}/{model.name}"
        if run_name is not None and model is not None
        else (model.name if model is not None else base.name)
    )
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "runtime": "gguf",
        "run": run_name,
        "reference": {"model": ref_label, "made": made, "artifact": reference},
        "rows": rows,
        "context": eval_context,
        "eval_context": eval_context,
        "files": judged,
    }
    if int(context) != eval_context:
        document["requested_context"] = int(context)
    if kv_str is not None:
        document["kv_quant"] = kv_str
    if cpu_moe is not None:
        document["cpu_moe"] = cpu_moe
    if allocation is not None:
        document["allocation"] = dict(allocation)
    if vocab_trim_doc is not None:
        document["vocab_trim"] = vocab_trim_doc
    if prune_experts_doc is not None:
        document["prune_experts"] = prune_experts_doc
    if active_prompts and server_bin is not None:
        chats = sum(1 for p in active_prompts if not isinstance(p, str))
        document["rollouts"] = {
            "prompts": len(active_prompts),
            "chat_template": chats,
            "text": len(active_prompts) - chats,
            "template_kwargs": template_kwargs,
        }
    if long_context_doc is not None:
        document["long_context_recall"] = long_context_doc
    if agent_verdict_doc is not None:
        document["agent_verdict"] = agent_verdict_doc

    _write_quantized_json(out, document)
    return document


_DEFAULT_LORA_GGUF_PROMPTS: tuple[str, ...] = (
    "Explain in two concise sentences why version control matters for software teams.",
    "List three prime numbers greater than 20 and verify each is prime.",
    "Write a single Python function named add(a, b) that returns their sum.",
    "Summarize the difference between RAM and SSD storage in one short paragraph.",
)


def _aggregate_rollout_speed(timings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize tokens/second across per-prompt ``llama-server`` completion timings."""
    total_prompt_n = sum(int(t.get("prompt_n") or 0) for t in timings)
    total_prompt_ms = sum(float(t.get("prompt_ms") or 0.0) for t in timings)
    total_pred_n = sum(int(t.get("predicted_n") or 0) for t in timings)
    total_pred_ms = sum(float(t.get("predicted_ms") or 0.0) for t in timings)

    if total_prompt_n > 0 and total_prompt_ms > 0.0:
        prompt_tps: float | None = total_prompt_n / (total_prompt_ms / 1000.0)
    else:
        prompt_rates = [
            float(t["prompt_per_second"])
            for t in timings
            if t.get("prompt_per_second") is not None and math.isfinite(float(t["prompt_per_second"]))
        ]
        prompt_tps = (math.fsum(prompt_rates) / len(prompt_rates)) if prompt_rates else None

    if total_pred_n > 0 and total_pred_ms > 0.0:
        gen_tps: float | None = total_pred_n / (total_pred_ms / 1000.0)
    else:
        gen_rates = [
            float(t["predicted_per_second"])
            for t in timings
            if t.get("predicted_per_second") is not None
            and math.isfinite(float(t["predicted_per_second"]))
        ]
        gen_tps = (math.fsum(gen_rates) / len(gen_rates)) if gen_rates else None

    return {
        "prompt_tokens_per_second": prompt_tps,
        "generated_tokens_per_second": gen_tps,
        "prompt_tokens": total_prompt_n,
        "generated_tokens": total_pred_n,
    }


def judge_lora_gguf(
    base_gguf: str | Path,
    lora_gguf: str | Path,
    *,
    prompts: Sequence[str | Mapping[str, Any] | Sequence[Mapping[str, Any]]] | None = None,
    max_tokens: int = 128,
    output_dir: str | Path | None = None,
    data_file: str | Path | None = None,
    run_dir: str | Path | None = None,
    calibration_file: str | Path | None = None,
    max_prompts: int = 16,
    context: int = CONTEXT,
    kv_quant: str | None = None,
    cpu_moe: int | None = None,
    tools_dir: Path | None = None,
    log: Path | None = None,
    verbose: bool = True,
    template_kwargs: Mapping[str, Any] | None = None,
    startup_timeout: float | None = None,
    scorer: Callable[[Any, str], bool | float] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run a paired ``base.gguf`` vs ``base.gguf + --lora adapter.gguf`` verdict via ``llama-server``.

    Starts ``llama-server`` sequentially — first on ``base_gguf`` alone, then (after clean
    termination) on ``base_gguf --lora lora_gguf`` — so two model instances never coexist in
    VRAM or RAM and **zero** 16-bit GGUF reference is required. Computes paired token divergence
    (confirming the adapter is loaded and active), EOS/repetition-loop/garbage sanity checks,
    McNemar/Wilson paired statistics (on generation health and, when ``scorer`` is supplied, on
    task accuracy), and prompt/generation throughput.
    """
    from actuator.compress._gguf_io import kv_get, read_gguf_header
    from actuator.eval import sanity as eval_sanity
    from actuator.eval import stats as eval_stats

    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(f"judge_lora_gguf() got unexpected keyword argument(s): {unknown}")

    base_path = Path(base_gguf).expanduser().absolute()
    lora_path = Path(lora_gguf).expanduser().absolute()
    if not base_path.is_file():
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: base GGUF file not found at {base_path}.",
            code="incompatible_block",
            facts={"base_gguf": str(base_path)},
        )
    if not lora_path.is_file():
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: LoRA GGUF file not found at {lora_path}.",
            code="incompatible_block",
            facts={"lora_gguf": str(lora_path)},
        )
    lora_header = read_gguf_header(lora_path)
    if kv_get(lora_header, "general.type") != "adapter" or kv_get(lora_header, "adapter.type") != "lora":
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: {lora_path.name} is not a llama.cpp LoRA adapter GGUF "
            f"(general.type={kv_get(lora_header, 'general.type')!r}, "
            f"adapter.type={kv_get(lora_header, 'adapter.type')!r}).",
            code="incompatible_block",
            facts={"lora_gguf": str(lora_path)},
        )

    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: max_tokens must be a positive integer, got {max_tokens!r}."
        )
    if cpu_moe is not None and (not isinstance(cpu_moe, int) or isinstance(cpu_moe, bool) or cpu_moe < 0):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: cpu_moe must be a non-negative integer, got {cpu_moe!r}."
        )
    norm_kv = _normalize_kv_quant("gguf", kv_quant)
    kv_str = str(norm_kv) if norm_kv is not None else None
    eval_context = max(int(context), int(max_tokens) + 256)
    tools_root = None if tools_dir is None else Path(tools_dir).expanduser().absolute()
    server_bin = _tool("llama-server", tools_dir=tools_root)

    run_path = None if run_dir is None else Path(run_dir).expanduser().absolute()
    active_prompts: list[str | list[dict[str, Any]]] = []
    if prompts is not None:
        for item in prompts:
            if isinstance(item, str):
                if item.strip():
                    active_prompts.append(item)
            elif isinstance(item, Mapping):
                q = _rollout_question(item)
                if q.strip() if isinstance(q, str) else bool(q):
                    active_prompts.append(q)
            elif isinstance(item, Sequence):
                turns = [dict(t) for t in item if isinstance(t, Mapping)]
                if turns:
                    active_prompts.append(turns)
    elif data_file is not None or run_path is not None:
        _, _, _, loaded_prompts = _load_eval_rows(run_path, data_file, calibration_file)
        active_prompts = list(loaded_prompts)
    else:
        active_prompts = list(_DEFAULT_LORA_GGUF_PROMPTS)

    active_prompts = active_prompts[: max(1, int(max_prompts))]
    if not active_prompts:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: no non-empty prompts were provided for LoRA GGUF evaluation."
        )

    out = Path(output_dir).expanduser().absolute() if output_dir is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    work_parent = out if out is not None else lora_path.parent

    base_timings: list[dict[str, Any]] = []
    lora_timings: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix=".actuator-lora-judge-", dir=work_parent) as work:
        started = Path(work) / "tools"
        started.mkdir()
        if verbose:
            print(
                f"  running {len(active_prompts)} greedy rollout(s) on base {base_path.name} (llama-server)",
                flush=True,
            )
        base_seqs, base_texts, base_eos = _gguf_rollouts(
            server_bin,
            base_path,
            active_prompts,
            rollout_tokens=max_tokens,
            eval_context=eval_context,
            kv_quant=kv_str,
            cpu_moe=cpu_moe,
            log=log,
            cwd=started,
            template_kwargs=template_kwargs,
            startup_timeout=startup_timeout,
            lora_gguf=None,
            timings_out=base_timings,
        )
        if verbose:
            print(
                f"  running {len(active_prompts)} greedy rollout(s) on {base_path.name} + --lora {lora_path.name} (llama-server)",
                flush=True,
            )
        lora_seqs, lora_texts, lora_eos = _gguf_rollouts(
            server_bin,
            base_path,
            active_prompts,
            rollout_tokens=max_tokens,
            eval_context=eval_context,
            kv_quant=kv_str,
            cpu_moe=cpu_moe,
            log=log,
            cwd=started,
            template_kwargs=template_kwargs,
            startup_timeout=startup_timeout,
            lora_gguf=lora_path,
            timings_out=lora_timings,
        )

    rollout_comparison = compute_rollout_divergence(
        base_seqs, lora_seqs, rollout_tokens=max_tokens
    )
    sanity_report = evaluate_rollout_sanity(
        base_texts,
        lora_texts,
        eos_ref=base_eos,
        eos_quant=lora_eos,
        rollout_tokens=max_tokens,
    )

    n = len(active_prompts)
    changed_prompts = sum(1 for b, a in zip(base_seqs, lora_seqs, strict=True) if b != a)
    full_eos = int(max_tokens) >= 128 or all(base_eos)
    base_health = [
        not eval_sanity.inspect_reply(txt, eos_stopped=eos if full_eos else None)["failed"]
        for txt, eos in zip(base_texts, base_eos, strict=True)
    ]
    lora_health = [
        not eval_sanity.inspect_reply(txt, eos_stopped=eos if full_eos else None)["failed"]
        for txt, eos in zip(lora_texts, lora_eos, strict=True)
    ]
    health_stats = eval_stats.paired_verdict_statistics(base_health, lora_health)
    base_health_hits = sum(1 for ok in base_health if ok)
    lora_health_hits = sum(1 for ok in lora_health if ok)
    paired_verdict: dict[str, Any] = {
        "generation_health": {
            "n": n,
            "base_passed": base_health_hits,
            "lora_passed": lora_health_hits,
            "base_rate": base_health_hits / n,
            "lora_rate": lora_health_hits / n,
            "base_wilson_ci": list(eval_stats.wilson_interval(base_health_hits, n)),
            "lora_wilson_ci": list(eval_stats.wilson_interval(lora_health_hits, n)),
            "statistics": health_stats,
        }
    }

    task_regressed = False
    if scorer is not None:
        base_scores = [scorer(prompt, text) for prompt, text in zip(active_prompts, base_texts, strict=True)]
        lora_scores = [scorer(prompt, text) for prompt, text in zip(active_prompts, lora_texts, strict=True)]
        if eval_stats.is_binary_outcomes(base_scores, lora_scores):
            task_stats = eval_stats.paired_verdict_statistics(base_scores, lora_scores)
            b_hits = sum(1 for s in base_scores if bool(s))
            l_hits = sum(1 for s in lora_scores if bool(s))
            task_regressed = bool(
                task_stats
                and eval_stats.significant_regression(
                    better=int(task_stats["gains"]), worse=int(task_stats["losses"])
                )
            )
            paired_verdict["task"] = {
                "kind": "binary",
                "n": n,
                "base_hits": b_hits,
                "lora_hits": l_hits,
                "base_rate": b_hits / n,
                "lora_rate": l_hits / n,
                "base_wilson_ci": list(eval_stats.wilson_interval(b_hits, n)),
                "lora_wilson_ci": list(eval_stats.wilson_interval(l_hits, n)),
                "statistics": task_stats,
                "significant_improvement": bool(
                    task_stats
                    and eval_stats.significant_improvement(
                        better=int(task_stats["gains"]), worse=int(task_stats["losses"])
                    )
                ),
                "significant_regression": task_regressed,
            }
        else:
            b_floats = [float(s) for s in base_scores]
            l_floats = [float(s) for s in lora_scores]
            cont_stats = eval_stats.continuous_paired_test(b_floats, l_floats)
            task_regressed = bool(eval_stats.continuous_significant_regression(cont_stats))
            paired_verdict["task"] = {
                "kind": "continuous",
                "n": n,
                "base_mean": math.fsum(b_floats) / n,
                "lora_mean": math.fsum(l_floats) / n,
                "statistics": cont_stats,
                "significant_improvement": bool(
                    eval_stats.continuous_significant_improvement(cont_stats)
                ),
                "significant_regression": task_regressed,
            }

    base_speed = _aggregate_rollout_speed(base_timings)
    lora_speed = _aggregate_rollout_speed(lora_timings)
    gen_ratio: float | None = None
    if (
        base_speed["generated_tokens_per_second"]
        and lora_speed["generated_tokens_per_second"]
        and base_speed["generated_tokens_per_second"] > 0
    ):
        gen_ratio = (
            lora_speed["generated_tokens_per_second"] / base_speed["generated_tokens_per_second"]
        )

    verdict = "passed" if (sanity_report["passed"] and not task_regressed) else "failed"
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "runtime": "gguf-lora",
        "base_gguf": _identity(base_path, format_name="gguf"),
        "lora_gguf": _identity(lora_path, format_name="lora-gguf"),
        "lora_metadata": {
            "architecture": kv_get(lora_header, "general.architecture"),
            "alpha": kv_get(lora_header, "adapter.lora.alpha"),
            "tensor_count": lora_header.tensor_count,
            "base_gguf_provenance": kv_get(lora_header, "adapter.actuator.base_gguf"),
        },
        "context": eval_context,
        "max_tokens": int(max_tokens),
        "n_prompts": n,
        "rollout_comparison": rollout_comparison,
        "adapter_effect": {
            "n_prompts": n,
            "changed_prompts": changed_prompts,
            "change_rate": changed_prompts / n,
        },
        "sanity": sanity_report,
        "paired_verdict": paired_verdict,
        "speed": {
            "base": base_speed,
            "lora": lora_speed,
            "lora_vs_base_gen_ratio": gen_ratio,
        },
        "verdict": verdict,
        "outputs": [
            {
                "prompt": p,
                "base_text": bt,
                "lora_text": lt,
                "base_eos": be,
                "lora_eos": le,
                "changed": bs != ls,
            }
            for p, bt, lt, be, le, bs, ls in zip(
                active_prompts,
                base_texts,
                lora_texts,
                base_eos,
                lora_eos,
                base_seqs,
                lora_seqs,
                strict=True,
            )
        ],
    }
    if kv_str is not None:
        document["kv_quant"] = kv_str
    if cpu_moe is not None:
        document["cpu_moe"] = cpu_moe

    if out is not None:
        _write_quantized_json(out, document)
    return document


def _detect_hf_quant_type(model_dir: Path, runtime: str) -> str:
    """Best-effort short label describing a quantized HF directory's scheme."""
    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = {}
        qcfg = cfg.get("quantization_config")
        if isinstance(qcfg, Mapping):
            groups = qcfg.get("config_groups")
            if isinstance(groups, Mapping) and groups:
                first = next(iter(groups.values()))
                if isinstance(first, Mapping):
                    weights = first.get("weights") or {}
                    acts = first.get("input_activations") or {}
                    w_bits = weights.get("num_bits")
                    w_type = weights.get("type")
                    a_bits = acts.get("num_bits") if isinstance(acts, Mapping) else None
                    if w_bits and a_bits:
                        return f"{w_type or 'q'}{w_bits}a{a_bits}"
                    if w_bits:
                        return f"{w_type or 'q'}{w_bits}"
            qtype = qcfg.get("quant_type")
            if isinstance(qtype, Mapping) and qtype.get("_type"):
                return str(qtype["_type"])
            if isinstance(qtype, Mapping):
                # torchao's per-module form: {"default": {"_type": "Int4WeightOnlyConfig", ...}}.
                names = sorted(
                    {str(v["_type"]) for v in qtype.values() if isinstance(v, Mapping) and v.get("_type")}
                )
                if names:
                    return "+".join(names)
            if qtype:
                return str(qtype)
            method = qcfg.get("quant_method")
            if method:
                return str(method)
        elif qcfg is None:
            # No quantization at all (a rotated or pruned 16-bit checkpoint): its dtype.
            dtype = cfg.get("dtype") or cfg.get("torch_dtype")
            text_cfg = cfg.get("text_config")
            if dtype is None and isinstance(text_cfg, Mapping):
                dtype = text_cfg.get("dtype") or text_cfg.get("torch_dtype")
            if isinstance(dtype, str) and dtype:
                return dtype
    return runtime


def _validate_and_inspect_adapter(
    adapter_path: str | Path,
) -> tuple[Path, dict[str, Any], int]:
    """Verify a PEFT/EoRA adapter directory and return ``(path, metadata_dict, rank)``."""
    p = Path(adapter_path).expanduser().absolute()
    if not p.is_dir():
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter directory not found at {p}.",
            code="compat_conflict",
            facts={"adapter_path": str(p)},
        )
    cfg_path = p / "adapter_config.json"
    if not cfg_path.is_file():
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter directory {p} is missing adapter_config.json.",
            code="compat_conflict",
            facts={"adapter_path": str(p)},
        )
    weight_files = sorted(p.glob("*.safetensors"))
    if not weight_files:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter directory {p} contains no *.safetensors weight files.",
            code="compat_conflict",
            facts={"adapter_path": str(p)},
        )
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: could not read {cfg_path}: {exc}.",
            code="compat_conflict",
            facts={"adapter_path": str(p)},
        ) from exc
    if not isinstance(cfg, Mapping):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: {cfg_path} must be a JSON object.",
            code="compat_conflict",
            facts={"adapter_path": str(p)},
        )
    if "r" in cfg:
        raw_rank = cfg["r"]
        if not isinstance(raw_rank, int) or isinstance(raw_rank, bool) or raw_rank < 1:
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: {cfg_path} declares invalid adapter rank r={raw_rank!r} "
                "(must be a positive integer >= 1).",
                code="compat_conflict",
                facts={"adapter_path": str(p), "adapter_rank": raw_rank},
            )
        rank = int(raw_rank)
    else:
        rank = 64
    digest = inspect_artifact(p, format_name="adapter").digest
    info: dict[str, Any] = {
        "path": str(p),
        "sha256": digest,
        "rank": rank,
    }
    if (p / "eora_receipt.json").is_file():
        info["method"] = "eora"
    return p, info, rank


def _require_torch_stack(
    runtime: str,
    *,
    kv_quant: str | None = None,
    has_adapter: bool = False,
) -> None:
    """Fail loudly with exact install instructions if required Python packages are absent."""
    missing = [pkg for pkg in ("torch", "transformers") if importlib.util.find_spec(pkg) is None]
    if missing:
        extra = "cuda" if runtime == "torchao" else "trl"
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: {runtime} quantized evaluation needs {', '.join(missing)}: "
            f"{install_command(extra)}",
            code="engine_missing",
            facts={"runtime": runtime, "missing": missing},
            remedies=({"command": install_command(extra)},),
        )
    if has_adapter and importlib.util.find_spec("peft") is None:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: evaluating a quantized artifact with a PEFT/EoRA adapter "
            f"requires peft: {install_command('trl')}",
            code="engine_missing",
            facts={"runtime": runtime, "missing": ["peft"]},
            remedies=({"command": install_command("trl")},),
        )
    if runtime == "torchao" and importlib.util.find_spec("torchao") is None:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: TorchAO quantized evaluation needs torchao: "
            f"{install_command('cuda')}",
            code="engine_missing",
            facts={"runtime": "torchao", "missing": ["torchao"]},
            remedies=({"command": install_command("cuda")},),
        )
    if runtime == "vllm":
        has_ct = importlib.util.find_spec("compressed_tensors") is not None
        has_vllm = importlib.util.find_spec("vllm") is not None
        if kv_quant == "fp8" and not has_vllm:
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: an FP8 KV cache is measured in vLLM itself, which is not "
                f"installed here: {install_command('vllm')}",
                code="engine_missing",
                facts={"runtime": "vllm", "kv_quant": "fp8", "missing": ["vllm"]},
                remedies=({"command": install_command("vllm")},),
            )
        if not has_ct and not has_vllm:
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: a vLLM checkpoint is judged with vLLM and the "
                f"compressed-tensors package it brings, and neither is installed here: "
                f"{install_command('vllm')}",
                code="engine_missing",
                facts={"runtime": "vllm", "missing": ["compressed_tensors", "vllm"]},
                remedies=({"command": install_command("vllm")},),
            )


def _load_hf_causal_lm(model_path: Path, torch_mod: Any, transformers_mod: Any) -> Any:
    """Load a causal LM on CUDA if available (otherwise CPU) cleanly across transformers builds."""
    from actuator.adapters.loading import _original_kernels

    _original_kernels()
    kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
    if torch_mod.cuda.is_available():
        kwargs["device_map"] = "auto"
    try:
        model = transformers_mod.AutoModelForCausalLM.from_pretrained(
            str(model_path), dtype="auto", use_kernels=False, **kwargs
        )
    except TypeError:
        try:
            model = transformers_mod.AutoModelForCausalLM.from_pretrained(
                str(model_path), dtype="auto", **kwargs
            )
        except TypeError:
            model = transformers_mod.AutoModelForCausalLM.from_pretrained(
                str(model_path), torch_dtype="auto", **kwargs
            )
    model.eval()
    return model


def _attach_online_transforms(model: Any, model_path: Path) -> str | None:
    """Attach the rotations a compressed-tensors checkpoint applies to activations while it runs
    (QuIP's input rotations, ``quantization_config.transform_config``), and say so.

    Their weight side is already in the saved weights; the activation side is not, and
    transformers loads such a checkpoint without it (its compressed-tensors loader reads no
    transform config), so its logits are another model's: QuIP W4A16 on Qwen3-0.6B read KLD 15.9
    and top-1 agreement 0.000 that way, KLD 0.083 and 0.855 with them attached, while vLLM,
    which applies them itself, replied normally. They are attached as llm-compressor attaches
    them while it quantizes (compressed-tensors' ``apply_transform_config``, the online part
    only), with the checkpoint's own rotation matrices loaded in, so a random rotation is the
    one the weights were quantized with. ``None`` when the checkpoint has none."""
    try:
        cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    raw = (cfg.get("quantization_config") or {}).get("transform_config")
    if not isinstance(raw, Mapping) or not raw.get("config_groups"):
        return None
    try:
        from compressed_tensors.transform import TransformConfig, apply_transform_config
        from safetensors import safe_open
    except ImportError as exc:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: {model_path.name} rotates its layers' inputs while it runs, and "
            f"the compressed-tensors here cannot attach those rotations ({exc}), so its "
            f"logits would not be the model's: {install_command('vllm')}",
            code="engine_missing",
            facts={"runtime": "vllm", "missing": ["compressed_tensors.transform"]},
            remedies=({"command": install_command("vllm")},),
        ) from exc
    config = TransformConfig.model_validate(dict(raw))
    attached: set[str] = set()
    for group, scheme in config.config_groups.items():
        scheme.apply = [arg for arg in scheme.apply if arg.is_online()]
        attached.update(
            f"{group}_{getattr(arg.location, 'value', arg.location)}" for arg in scheme.apply
        )
    if not attached:
        return None
    apply_transform_config(model, config)
    state = model.state_dict()
    for file in sorted(model_path.glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as stream:
            for key in stream.keys():
                parts = key.rsplit(".", 2)
                if key in state and len(parts) == 3 and parts[1] in attached:
                    state[key].copy_(stream.get_tensor(key).to(state[key].dtype))
    return (
        f"{model_path.name} rotates its layers' inputs while it runs "
        f"({', '.join(sorted(attached))}); transformers does not apply that itself, so the "
        f"judge attached them with compressed-tensors, as vLLM serves it"
    )


def _model_input_device(model: Any, torch_mod: Any) -> Any:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")


def _torch_greedy_rollouts(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    rollout_tokens: int,
    torch_mod: Any,
    *,
    speed: bool = False,
    template_kwargs: Mapping[str, Any] | None = None,
) -> tuple[list[list[int]], list[str], list[bool], float | None]:
    """Greedy ``rollout_tokens`` generation on ``prompts`` with EOS tracking and optional tok/s.

    Chat turn prompts are rendered via ``tokenizer.apply_chat_template(..., tokenize=False,
    add_generation_prompt=True)`` (forwarding ``template_kwargs`` such as ``enable_thinking``)
    and encoded without duplicate special tokens. A reply ends at any of the ids ``generate``
    stops on: the tokenizer's end token and the model's ``generation_config.eos_token_id``
    (Qwen3 stops on two), so a reply that ended on either counts as stopped and its end token
    is never part of the compared tokens. Per-prompt CUDA tensors are released in ``finally``
    so none survive into subsequent model loads or child processes."""
    device = _model_input_device(model, torch_mod)
    eos_ids: set[int] = set()
    generation_config = getattr(model, "generation_config", None)
    for raw_eos in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(generation_config, "eos_token_id", None),
    ):
        if isinstance(raw_eos, int):
            eos_ids.add(raw_eos)
        elif isinstance(raw_eos, (list, tuple, set)):
            eos_ids.update(int(x) for x in raw_eos if isinstance(x, int))
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None and eos_ids:
        pad_id = next(iter(eos_ids))

    token_seqs: list[list[int]] = []
    texts: list[str] = []
    stopped: list[bool] = []
    gen_tokens_total = 0
    gen_seconds_total = 0.0

    for prompt in prompts:
        rendered, templated = _render_rollout_prompt(
            tokenizer, prompt, template_kwargs=template_kwargs
        )
        encoded = None
        input_ids = None
        attention_mask = None
        gen_out = None
        try:
            encoded = tokenizer(
                rendered, return_tensors="pt", add_special_tokens=not templated
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            prompt_len = int(input_ids.shape[1])

            if speed and torch_mod.cuda.is_available():
                torch_mod.cuda.synchronize()
            t0 = time.perf_counter()
            with torch_mod.inference_mode():
                gen_out = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=int(rollout_tokens),
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=pad_id,
                )
            if speed and torch_mod.cuda.is_available():
                torch_mod.cuda.synchronize()
            t1 = time.perf_counter()

            raw_new = [int(t) for t in gen_out[0][prompt_len:].tolist()]
        finally:
            del encoded, input_ids, attention_mask, gen_out
        gen_tokens_total += len(raw_new)
        gen_seconds_total += max(0.0, t1 - t0)

        eos_hit = False
        trimmed: list[int] = []
        for tok in raw_new:
            if tok in eos_ids:
                eos_hit = True
                break
            trimmed.append(tok)
        token_seqs.append(trimmed[:rollout_tokens])
        texts.append(tokenizer.decode(trimmed, skip_special_tokens=True))
        stopped.append(eos_hit)

    gen_tps = (
        float(gen_tokens_total / gen_seconds_total)
        if speed and gen_seconds_total > 0 and gen_tokens_total > 0
        else None
    )
    return token_seqs, texts, stopped, gen_tps


_VLLM_ROLLOUTS = "vllm-rollouts"
"""The argument that makes ``python -m actuator.eval.quantized`` the vLLM rollout child
(:func:`_vllm_rollouts_child`)."""


def _end_ids(tokenizer: Any, model_path: Path) -> list[int]:
    """The ids a reply ends on: the tokenizer's end token and ``generation_config.json``'s
    ``eos_token_id`` (one id or a list), as ``generate`` and vLLM both stop on them."""
    ids: set[int] = set()
    raw = [getattr(tokenizer, "eos_token_id", None)]
    gen_cfg = model_path / "generation_config.json"
    if gen_cfg.is_file():
        try:
            raw.append(json.loads(gen_cfg.read_text(encoding="utf-8")).get("eos_token_id"))
        except (OSError, ValueError, AttributeError):
            pass
    for value in raw:
        if isinstance(value, int):
            ids.add(value)
        elif isinstance(value, (list, tuple)):
            ids.update(int(x) for x in value if isinstance(x, int))
    return sorted(ids)


def _vllm_greedy_rollouts(
    model_path: Path,
    prompts: Sequence[str],
    rollout_tokens: int,
    *,
    end_ids: Sequence[int],
    max_model_len: int,
    log_path: Path,
    kv_quant: str | None = None,
    speed: bool = False,
    disabled_kernels: Sequence[str] = (),
    prompt_token_ids: Sequence[Sequence[int]] | None = None,
    adapter_path: Path | None = None,
    adapter_rank: int | None = None,
) -> tuple[list[list[int]], list[str], list[bool], float | None, float | None]:
    """Greedy ``rollout_tokens`` rollouts of ``model_path`` in vLLM itself (with its FP8 KV
    cache when ``kv_quant == 'fp8'``): ``(token_seqs, texts, stopped, prompt_tps, gen_tps)``.

    vLLM runs in a child process (``python -m actuator.eval.quantized``), so the GPU memory its
    engine holds is the operating system's again when the child ends and the next model loads
    into a free card; one engine per process is also the only way vLLM releases it reliably.
    Its replies are cut at ``end_ids`` as :func:`_torch_greedy_rollouts` cuts them, so a reply
    that ended counts the same in both engines. With ``speed``, the child also times a one-token
    pass over the prompts (prefill) and the whole rollout, both batched as vLLM serves them.

    ``disabled_kernels`` are added to vLLM's ``VLLM_DISABLED_KERNELS`` for this run.
    ``prompt_token_ids``, when provided, passes exact pre-rendered chat-templated token IDs to
    vLLM so chat prompts are never double-BOS'd.

    vLLM's own output goes to ``log_path``; it is kept only when vLLM fails, and the refusal
    names its error lines (the root cause is printed by vLLM's engine process well above the
    last traceback) and the file."""
    kv_cache_dtype = _vllm_kv_cache_dtype(kv_quant)
    with tempfile.TemporaryDirectory(
        prefix="actuator-vllm-", ignore_cleanup_errors=True
    ) as work_str:
        work = Path(work_str)
        spec_file = work / "spec.json"
        out_file = work / "out.json"
        spec_payload: dict[str, Any] = {
            "model": str(model_path),
            "prompts": list(prompts),
            "rollout_tokens": int(rollout_tokens),
            "end_ids": [int(i) for i in end_ids],
            "max_model_len": int(max_model_len),
            "kv_quant": kv_cache_dtype,
            "speed": bool(speed),
        }
        if prompt_token_ids is not None:
            spec_payload["prompt_token_ids"] = [[int(t) for t in ids] for ids in prompt_token_ids]
        if adapter_path is not None:
            spec_payload["adapter_path"] = str(adapter_path)
            from actuator.eval import quantized_longctx

            spec_payload["max_lora_rank"] = quantized_longctx.vllm_max_lora_rank(adapter_rank)
        spec_file.write_text(json.dumps(spec_payload), encoding="utf-8")
        env = dict(os.environ)
        if disabled_kernels:
            named = [k for k in env.get("VLLM_DISABLED_KERNELS", "").split(",") if k]
            env["VLLM_DISABLED_KERNELS"] = ",".join(dict.fromkeys([*named, *disabled_kernels]))
        with log_path.open("w", encoding="utf-8") as sink:
            done = subprocess.run(
                [sys.executable, "-m", "actuator.eval.quantized", _VLLM_ROLLOUTS, str(spec_file),
                 str(out_file)],
                stdout=sink,
                stderr=subprocess.STDOUT,
                check=False,
                env=env,
            )
        if done.returncode != 0 or not out_file.is_file():
            errors = _vllm_error_lines(log_path.read_text(encoding="utf-8", errors="replace"))
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: vLLM stopped with an error (exit {done.returncode}) while "
                f"generating with {model_path.name}:\n"
                + ("\n".join(f"  {line}" for line in errors) or "  (it printed no error line)")
                + f"\nIts whole output: {log_path}",
                code="runtime_failed",
                facts={
                    "runtime": "vllm",
                    "model": model_path.name,
                    "exit": done.returncode,
                    "log": str(log_path),
                },
            )
        result = json.loads(out_file.read_text(encoding="utf-8"))
    log_path.unlink(missing_ok=True)
    return (
        [list(seq) for seq in result["token_seqs"]],
        list(result["texts"]),
        list(result["stopped"]),
        result.get("prompt_tps"),
        result.get("gen_tps"),
    )


_ERROR_LINE = re.compile(r"[A-Za-z_][\w.]*(?:Error|Exception): .+")
_LOG_PREFIX = re.compile(r"^\(\w+ pid=\d+\)\s+(?:\w+\s+\S+\s+\S+\s+\[[^\]]*\]\s+)?")


def _vllm_error_lines(log: str, limit: int = 4) -> list[str]:
    """The distinct ``SomeError: message`` lines of a vLLM log in the order printed (the
    engine process's ``(EngineCore pid=N) ERROR ... [file:line]`` prefix removed), the last
    ``limit`` of them: the root cause comes before vLLM's own "initialization failed"."""
    found: list[str] = []
    for raw in log.splitlines():
        line = _LOG_PREFIX.sub("", raw).strip()
        if _ERROR_LINE.fullmatch(line) and line not in found:
            found.append(line)
    return found[-limit:]


_VLLM_KV_FLOOR = 2 << 30
"""The least KV cache the judge gives vLLM (:func:`_vllm_kv_cache_bytes`)."""

_VLLM_OVERHEAD = 3 << 30
"""What a vLLM engine holds besides its weights and KV cache: activations, CUDA graphs, its
CUDA context."""


def _weights_bytes(model_path: Path) -> int:
    """The size of a checkpoint's weight files, which is what its weights take on the card
    (its ``.bin`` files only where it has no ``.safetensors``, as some repositories ship both)."""
    files = list(model_path.glob("*.safetensors")) or list(model_path.glob("*.bin"))
    return sum(p.stat().st_size for p in files)


_CUTLASS_INT8 = "CutlassInt8ScaledMMLinearKernel"
"""vLLM 0.33's first INT8 W8A8 kernel on CUDA. It calls itself supported on every card but is
not built for compute capability 10 and above ("Int8 not supported on SM120. Use FP8
quantization instead, or run on older arch (SM < 100)"), where vLLM stops at startup; with it
named in ``VLLM_DISABLED_KERNELS`` vLLM takes its next one, ``TritonInt8ScaledMMLinearKernel``
(seen working on an RTX PRO 6000, compute capability 12.0)."""


def _int8_activations(model_path: Path) -> bool:
    """Whether a compressed-tensors checkpoint quantizes activations to INT8 (W8A8, SmoothQuant)."""
    try:
        cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    groups = (cfg.get("quantization_config") or {}).get("config_groups") or {}
    for group in groups.values() if isinstance(groups, dict) else ():
        acts = group.get("input_activations") if isinstance(group, dict) else None
        if isinstance(acts, dict) and acts.get("type") == "int" and acts.get("num_bits") == 8:
            return True
    return False


def _fits_in_vllm(model_path: Path, free: int) -> bool:
    """Whether vLLM can hold ``model_path`` with the judge's least cache in ``free`` bytes."""
    return _weights_bytes(model_path) + _VLLM_KV_FLOOR + _VLLM_OVERHEAD <= free


def _vllm_kv_cache_bytes(
    model_path: Path, *, sequences: int, max_model_len: int, kv_quant: str | None, room: int
) -> int | None:
    """The KV cache the judge's batch needs in vLLM: every prompt at full length at once, from
    ``config.json``'s attention shape, with a quarter on top and at least
    :data:`_VLLM_KV_FLOOR` (a model with recurrent layers also keeps a state per sequence
    there). ``None``, so vLLM sizes it from its share of the card as it does by default, where
    the config does not give the shape or the need is more than ``room``."""
    try:
        cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    layers = text.get("num_hidden_layers")
    heads = text.get("num_attention_heads")
    kv_heads = text.get("num_key_value_heads") or heads
    head_dim = text.get("head_dim")
    if not head_dim and isinstance(heads, int) and heads > 0:
        head_dim = int(text.get("hidden_size") or 0) // heads
    if not all(isinstance(v, int) and v > 0 for v in (layers, kv_heads, head_dim)):
        return None
    dtype = str(text.get("torch_dtype") or text.get("dtype") or cfg.get("torch_dtype") or "")
    width = 1 if kv_quant == "fp8" else 4 if dtype == "float32" else 2
    per_token = 2 * layers * kv_heads * head_dim * width
    need = max(_VLLM_KV_FLOOR, int(1.25 * per_token * sequences * (max_model_len + 16)))
    return need if need <= room else None


def _vllm_rollouts_child(spec_path: Path, out_path: Path) -> None:
    """The vLLM side of :func:`_vllm_greedy_rollouts`, run in its own process."""
    import torch
    import vllm

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    prompts = list(spec["prompts"])
    raw_token_ids = spec.get("prompt_token_ids")
    vllm_inputs: Any = (
        [{"prompt_token_ids": [int(t) for t in ids]} for ids in raw_token_ids]
        if isinstance(raw_token_ids, list) and len(raw_token_ids) == len(prompts)
        else prompts
    )
    model_path = Path(spec["model"])
    kv_cache_dtype = _vllm_kv_cache_dtype(spec.get("kv_quant"))
    free, total = torch.cuda.mem_get_info()
    # vLLM refuses to start when its share is more than the card has free (another process,
    # or a desktop, may hold some): take what is free, less a margin, up to its own default.
    share = min(0.9, free / total - 0.04)
    kwargs: dict[str, Any] = {
        "model": str(model_path),
        "max_model_len": int(spec["max_model_len"]),
        "gpu_memory_utilization": share,
        "enable_prefix_caching": False,
        "seed": 0,
        "kv_cache_dtype": kv_cache_dtype,
    }
    # The cache vLLM would fill from that share by default is most of the card, for a batch
    # of a few prompts; anything else on the card (a model loaded for chat, another job) then
    # has nothing left to grow into. Size it to the batch where the shape is known; vLLM then
    # also skips its memory profiling, which fails when another process frees memory meanwhile.
    weights = _weights_bytes(model_path)
    kv_bytes = _vllm_kv_cache_bytes(
        model_path,
        sequences=len(prompts),
        max_model_len=int(spec["max_model_len"]),
        kv_quant=kv_cache_dtype,
        room=int(share * total) - weights - _VLLM_OVERHEAD,
    )
    if kv_bytes is not None:
        kwargs["kv_cache_memory_bytes"] = kv_bytes
        # With its cache given, vLLM uses the share only to check that much is free when it
        # starts: ask for what it will hold (weights, cache, 3 GiB for activations and CUDA
        # graphs), not all that was free a moment ago, which another process may have taken.
        kwargs["gpu_memory_utilization"] = (weights + kv_bytes + _VLLM_OVERHEAD) / total
    lora_request: Any = None
    raw_adapter = spec.get("adapter_path")
    if isinstance(raw_adapter, str) and raw_adapter.strip():
        from vllm.lora.request import LoRARequest

        from actuator.eval import quantized_longctx

        kwargs["enable_lora"] = True
        kwargs["max_lora_rank"] = quantized_longctx.vllm_max_lora_rank(spec.get("max_lora_rank"))
        lora_request = LoRARequest("eora", 1, raw_adapter)
    llm = vllm.LLM(**kwargs)
    end_ids = {int(i) for i in spec["end_ids"]}
    rollout_tokens = int(spec["rollout_tokens"])
    gen_kwargs: dict[str, Any] = {}
    if lora_request is not None:
        gen_kwargs["lora_request"] = lora_request
    prompt_tps = None
    if spec.get("speed"):
        t0 = time.perf_counter()
        first = llm.generate(
            vllm_inputs, vllm.SamplingParams(temperature=0.0, max_tokens=1), **gen_kwargs
        )
        elapsed = time.perf_counter() - t0
        prompt_tokens = sum(len(item.prompt_token_ids or ()) for item in first)
        prompt_tps = float(prompt_tokens / elapsed) if elapsed > 0 and prompt_tokens else None
    t0 = time.perf_counter()
    outputs = llm.generate(
        vllm_inputs,
        vllm.SamplingParams(temperature=0.0, max_tokens=rollout_tokens),
        **gen_kwargs,
    )
    elapsed = time.perf_counter() - t0
    token_seqs: list[list[int]] = []
    texts: list[str] = []
    stopped: list[bool] = []
    generated = 0
    for item in outputs:
        completion = item.outputs[0]
        raw = [int(t) for t in completion.token_ids]
        generated += len(raw)
        seq: list[int] = []
        ended = False
        for token in raw:
            if token in end_ids:
                ended = True
                break
            seq.append(token)
        token_seqs.append(seq[:rollout_tokens])
        texts.append(str(completion.text or ""))
        stopped.append(ended or (completion.finish_reason == "stop" and completion.stop_reason is None))
    gen_tps = float(generated / elapsed) if spec.get("speed") and elapsed > 0 and generated else None
    out_path.write_text(
        json.dumps(
            {
                "token_seqs": token_seqs,
                "texts": texts,
                "stopped": stopped,
                "prompt_tps": prompt_tps,
                "gen_tps": gen_tps,
            },
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def _vocab_size_for_model(model_path: Path, tokenizer: Any = None) -> int:
    """Vocabulary size for temp-storage preflight (config.json first, then tokenizer)."""
    cfg_path = model_path / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
            vs = text_cfg.get("vocab_size") or cfg.get("vocab_size")
            if isinstance(vs, int) and vs > 0:
                return vs
        except (OSError, ValueError):
            pass
    if tokenizer is not None:
        vs = getattr(tokenizer, "vocab_size", None)
        if isinstance(vs, int) and vs > 0:
            return vs
        try:
            length = len(tokenizer)
            if isinstance(length, int) and length > 0:
                return length
        except TypeError:
            pass
    return 131072


def _preflight_logit_cache_disk(
    work_dir: Path,
    *,
    total_tokens: int,
    vocab_size: int,
) -> None:
    """Refuse with ``code='disk_full'`` before writing float16 reference logits if the temp
    directory lacks enough free disk space (float16 byte estimate plus safety margin)."""
    if total_tokens <= 0 or vocab_size <= 0:
        return
    need_bytes = int(total_tokens) * int(vocab_size) * 2
    margin = max(need_bytes // 4, min(need_bytes, 64 << 20))
    required = need_bytes + margin
    try:
        free_bytes = shutil.disk_usage(work_dir).free
    except OSError:
        return
    if required > free_bytes:
        need_gib = required / (1 << 30)
        free_gib = free_bytes / (1 << 30)
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: caching float16 reference logits for {total_tokens:,} tokens "
            f"(vocab {vocab_size:,}) needs about {need_gib:.2f} GiB in {work_dir}, but only "
            f"{free_gib:.2f} GiB is free. Free disk space or lower --context and try again.",
            code="disk_full",
            facts={
                "dir": str(work_dir),
                "need_gib": round(need_gib, 2),
                "free_gib": round(free_gib, 2),
                "tokens": int(total_tokens),
                "vocab_size": int(vocab_size),
            },
        )


def _release_torch_cuda(torch_mod: Any) -> None:
    """Reclaim Python references and CUDA allocator cache cleanly between model loads."""
    gc.collect()
    if torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
        if hasattr(torch_mod.cuda, "ipc_collect"):
            torch_mod.cuda.ipc_collect()


def _run_torch_reference_pass(
    reference_path: Path,
    tokenized_rows: Sequence[tuple[int, list[int]]],
    work: Path,
    *,
    runtime: str,
    tokenizer: Any,
    active_prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    rollout_tokens: int,
    in_vllm: bool,
    template_kwargs: Mapping[str, Any] | None,
    torch_mod: Any,
    f_mod: Any,
    transformers_mod: Any,
) -> tuple[list[tuple[Path, list[int]]], float, list[list[int]], list[str], list[bool]]:
    """Isolated Pass 1 helper: score the 16-bit reference in float32, cache shift-normalized
    float16 logits to disk, and release every CUDA tensor and the model before returning."""
    ref_model = _load_hf_causal_lm(reference_path, torch_mod, transformers_mod)
    ref_device = _model_input_device(ref_model, torch_mod)
    saved_rows: list[tuple[Path, list[int]]] = []
    nll_ref_sum = 0.0
    ref_seqs: list[list[int]] = []
    ref_texts: list[str] = []
    ref_eos: list[bool] = []
    try:
        for idx, ids in tokenized_rows:
            ids_tensor = None
            outputs = None
            logits = None
            ref_logp_f32 = None
            targets_ref = None
            shifted = None
            try:
                ids_tensor = torch_mod.tensor([ids], dtype=torch_mod.long, device=ref_device)
                with torch_mod.inference_mode():
                    outputs = ref_model(input_ids=ids_tensor[:, :-1])
                    logits = outputs.logits[0].float()
                    if not bool(torch_mod.isfinite(logits).all().item()):
                        raise ActuatorRefusal(
                            f"{_NOT_COMPARED}: 16-bit reference produced non-finite logits on "
                            f"evaluation row {idx}.",
                            code="runtime_failed",
                            facts={"runtime": runtime, "stage": "reference", "row": idx},
                        )
                    # Compute exact float32 reference NLL BEFORE rounding logits to float16 on disk.
                    ref_logp_f32 = f_mod.log_softmax(logits, dim=-1)
                    targets_ref = ids_tensor[0, 1:].to(logits.device)
                    row_nll_ref = float(
                        (-ref_logp_f32.gather(-1, targets_ref[:, None]).squeeze(-1)).sum().item()
                    )
                    if not math.isfinite(row_nll_ref):
                        raise ActuatorRefusal(
                            f"{_NOT_COMPARED}: 16-bit reference produced non-finite NLL on "
                            f"evaluation row {idx}.",
                            code="runtime_failed",
                            facts={"runtime": runtime, "stage": "reference", "row": idx},
                        )
                    shifted = (
                        logits - logits.max(dim=-1, keepdim=True).values
                    ).to(torch_mod.float16).cpu()
                row_file = work / f"ref_row_{idx:04d}.pt"
                torch_mod.save(shifted, row_file)
                nll_ref_sum += row_nll_ref
                saved_rows.append((row_file, list(ids)))
            finally:
                del ids_tensor, outputs, logits, ref_logp_f32, targets_ref, shifted
        if not in_vllm and active_prompts:
            ref_seqs, ref_texts, ref_eos, _ = _torch_greedy_rollouts(
                ref_model,
                tokenizer,
                active_prompts,
                rollout_tokens,
                torch_mod,
                speed=False,
                template_kwargs=template_kwargs,
            )
    finally:
        del ref_model
        _release_torch_cuda(torch_mod)
    return saved_rows, nll_ref_sum, ref_seqs, ref_texts, ref_eos


def _has_packed_linear_without_weight(model: Any) -> bool:
    """Return True when ``model`` contains compressed-tensors packed linears whose ``.weight``
    attribute is absent or ``None`` (which breaks ``peft.PeftModel`` injection)."""
    for mod in model.modules():
        if getattr(mod, "weight_packed", None) is not None and getattr(mod, "weight", None) is None:
            return True
    return False


def _attach_inference_lora_hooks(
    model: Any,
    adapter_path: Path,
    torch_mod: Any,
) -> tuple[list[Any], list[Any]]:
    """Attach a read-only PEFT/EoRA LoRA adapter onto ``model`` via forward hooks.

    ``compressed-tensors`` W4A16 checkpoints replace ``nn.Linear.weight`` with ``weight_packed`` /
    ``weight_scale`` / ``weight_zero_point``. ``peft.PeftModel.from_pretrained`` inspects
    ``module.weight`` unconditionally and raises ``AttributeError`` on those layers. Forward
    hooks compute the exact LoRA residual ``(alpha / r) * B(A(x))`` (or ``alpha / sqrt(r)`` for
    rsLoRA) on every matched module and release all hooks and tensors in ``finally``.
    """
    from safetensors.torch import load_file

    f_mod = torch_mod.nn.functional
    cfg_path = adapter_path / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    peft_type = cfg.get("peft_type")
    if peft_type is not None and str(peft_type).upper() != "LORA":
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter at {adapter_path} declares peft_type={peft_type!r}, "
            "which is not supported for quantized hook evaluation.",
            code="compat_conflict",
            facts={"adapter_path": str(adapter_path), "peft_type": peft_type},
        )
    if cfg.get("use_dora"):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter at {adapter_path} sets use_dora=true, which is "
            "not supported for quantized hook evaluation.",
            code="compat_conflict",
            facts={"adapter_path": str(adapter_path)},
        )
    if cfg.get("lora_bias") or (cfg.get("bias") not in (None, "none")):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter at {adapter_path} sets LoRA bias terms, which are "
            "not supported for quantized hook evaluation.",
            code="compat_conflict",
            facts={"adapter_path": str(adapter_path)},
        )
    if cfg.get("fan_in_fan_out"):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter at {adapter_path} sets fan_in_fan_out=true, which is "
            "not supported for quantized hook evaluation.",
            code="compat_conflict",
            facts={"adapter_path": str(adapter_path)},
        )
    if cfg.get("modules_to_save"):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter at {adapter_path} defines modules_to_save, which is "
            "not supported for quantized hook evaluation.",
            code="compat_conflict",
            facts={"adapter_path": str(adapter_path)},
        )
    raw_r = cfg.get("r")
    if raw_r is None:
        default_r = 64
    elif isinstance(raw_r, bool) or not isinstance(raw_r, int) or raw_r <= 0:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter at {adapter_path} declares invalid rank r={raw_r!r}.",
            code="compat_conflict",
            facts={"adapter_path": str(adapter_path), "r": raw_r},
        )
    else:
        default_r = int(raw_r)
    raw_alpha = cfg.get("lora_alpha")
    if raw_alpha is None:
        default_alpha = float(default_r)
    elif isinstance(raw_alpha, bool) or not isinstance(raw_alpha, (int, float)):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter at {adapter_path} declares invalid lora_alpha={raw_alpha!r}.",
            code="compat_conflict",
            facts={"adapter_path": str(adapter_path), "lora_alpha": raw_alpha},
        )
    else:
        default_alpha = float(raw_alpha)
    use_rslora = bool(cfg.get("use_rslora", False))
    rank_pattern = cfg.get("rank_pattern") if isinstance(cfg.get("rank_pattern"), Mapping) else {}
    alpha_pattern = (
        cfg.get("alpha_pattern") if isinstance(cfg.get("alpha_pattern"), Mapping) else {}
    )

    weight_files = sorted(adapter_path.glob("*.safetensors"))
    pairs: dict[str, dict[str, Any]] = {}
    seen_adapter_name: str | None = None
    key_re = re.compile(r"^(?:base_model\.model\.)?(.+)\.(lora_A|lora_B)(?:\.([^.]+))?\.weight$")
    for wf in weight_files:
        tensors = load_file(str(wf), device="cpu")
        for key, tensor in tensors.items():
            m = key_re.match(key)
            if m is None:
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: unrecognized adapter tensor key {key!r} in {wf.name}.",
                    code="compat_conflict",
                    facts={"adapter_path": str(adapter_path), "key": key},
                )
            mod_name, part, adapter_label = m.group(1), m.group(2), m.group(3) or ""
            if seen_adapter_name is None:
                seen_adapter_name = adapter_label
            elif adapter_label != seen_adapter_name:
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: adapter at {adapter_path} mixes multiple adapter names "
                    f"({seen_adapter_name!r} and {adapter_label!r}).",
                    code="compat_conflict",
                    facts={"adapter_path": str(adapter_path)},
                )
            slot = pairs.setdefault(mod_name, {})
            if part in slot:
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: duplicate adapter tensor {part} for {mod_name} in {wf.name}.",
                    code="compat_conflict",
                    facts={"adapter_path": str(adapter_path), "module": mod_name},
                )
            slot[part] = tensor

    if not pairs:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter at {adapter_path} contains no LoRA A/B weight pairs.",
            code="compat_conflict",
            facts={"adapter_path": str(adapter_path)},
        )

    named_modules = dict(model.named_modules())
    missing: list[str] = []
    unpaired: list[str] = []
    for mod_name, slot in pairs.items():
        if "lora_A" not in slot or "lora_B" not in slot:
            unpaired.append(mod_name)
        elif mod_name not in named_modules:
            missing.append(mod_name)
    if unpaired:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter at {adapter_path} has unpaired LoRA tensors for "
            f"{', '.join(unpaired[:5])}.",
            code="compat_conflict",
            facts={"adapter_path": str(adapter_path), "unpaired": unpaired[:5]},
        )
    if missing:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter at {adapter_path} targets modules not present in the "
            f"quantized model ({', '.join(missing[:5])}).",
            code="compat_conflict",
            facts={"adapter_path": str(adapter_path), "missing": missing[:5]},
        )

    def _pattern_lookup(pattern: Mapping[str, Any], name: str, fallback: Any) -> Any:
        if name in pattern:
            return pattern[name]
        for pat_key, pat_val in pattern.items():
            if name.endswith(f".{pat_key}") or name == pat_key:
                return pat_val
            try:
                if re.fullmatch(str(pat_key), name) or re.search(str(pat_key), name):
                    return pat_val
            except re.error:
                continue
        return fallback

    handles: list[Any] = []
    held_tensors: list[Any] = []
    try:
        for mod_name, slot in pairs.items():
            mod = named_modules[mod_name]
            a_cpu = slot["lora_A"]
            b_cpu = slot["lora_B"]
            r_raw = _pattern_lookup(rank_pattern, mod_name, default_r)
            alpha_raw = _pattern_lookup(alpha_pattern, mod_name, default_alpha)
            if isinstance(r_raw, bool) or not isinstance(r_raw, int) or r_raw <= 0:
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: invalid LoRA rank {r_raw!r} on {mod_name}.",
                    code="compat_conflict",
                    facts={"adapter_path": str(adapter_path), "module": mod_name},
                )
            if isinstance(alpha_raw, bool) or not isinstance(alpha_raw, (int, float)):
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: invalid LoRA alpha {alpha_raw!r} on {mod_name}.",
                    code="compat_conflict",
                    facts={"adapter_path": str(adapter_path), "module": mod_name},
                )
            r_eff = int(r_raw)
            alpha_eff = float(alpha_raw)
            if a_cpu.ndim != 2 or b_cpu.ndim != 2 or a_cpu.shape[0] != b_cpu.shape[1]:
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: adapter tensor shape mismatch on {mod_name}: "
                    f"lora_A={tuple(a_cpu.shape)}, lora_B={tuple(b_cpu.shape)}.",
                    code="compat_conflict",
                    facts={"adapter_path": str(adapter_path), "module": mod_name},
                )
            if int(a_cpu.shape[0]) != r_eff:
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: adapter rank mismatch on {mod_name}: config r={r_eff} "
                    f"does not match lora_A shape {tuple(a_cpu.shape)}.",
                    code="compat_conflict",
                    facts={"adapter_path": str(adapter_path), "module": mod_name, "r": r_eff},
                )
            mod_in = getattr(mod, "in_features", None)
            mod_out = getattr(mod, "out_features", None)
            if isinstance(mod_in, int) and int(a_cpu.shape[1]) != mod_in:
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: adapter in_features mismatch on {mod_name}: "
                    f"lora_A has {int(a_cpu.shape[1])}, module expects {mod_in}.",
                    code="compat_conflict",
                    facts={"adapter_path": str(adapter_path), "module": mod_name},
                )
            if isinstance(mod_out, int) and int(b_cpu.shape[0]) != mod_out:
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: adapter out_features mismatch on {mod_name}: "
                    f"lora_B has {int(b_cpu.shape[0])}, module expects {mod_out}.",
                    code="compat_conflict",
                    facts={"adapter_path": str(adapter_path), "module": mod_name},
                )
            scale = alpha_eff / math.sqrt(r_eff) if use_rslora else alpha_eff / float(r_eff)

            dev = next((p.device for p in mod.parameters(recurse=False)), None)
            if dev is None or getattr(dev, "type", None) == "meta":
                dev = next((b.device for b in mod.buffers(recurse=False)), None)
            if dev is None or getattr(dev, "type", None) == "meta":
                dev = torch_mod.device("cpu")
            a_dev = a_cpu.to(device=dev)
            b_dev = b_cpu.to(device=dev, dtype=a_dev.dtype)
            held_tensors.append(a_dev)
            held_tensors.append(b_dev)

            def _make_hook(a_t: Any, b_t: Any, s_val: float) -> Any:
                def _hook(_module: Any, inputs: tuple[Any, ...], output: Any) -> Any:
                    x = inputs[0]
                    a_use = a_t if a_t.device == x.device else a_t.to(device=x.device)
                    b_use = b_t if b_t.device == x.device else b_t.to(device=x.device)
                    delta = f_mod.linear(f_mod.linear(x.to(dtype=a_use.dtype), a_use), b_use) * s_val
                    if isinstance(output, tuple):
                        first = output[0]
                        return (first + delta.to(dtype=first.dtype), *output[1:])
                    return output + delta.to(dtype=output.dtype)

                return _hook

            handles.append(mod.register_forward_hook(_make_hook(a_dev, b_dev, scale)))
    except Exception:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass
        held_tensors.clear()
        raise
    return handles, held_tensors


def _run_torch_quantized_pass(
    quantized_path: Path,
    saved_rows: Sequence[tuple[Path, list[int]]],
    *,
    runtime: str,
    tokenizer: Any,
    active_prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    rollout_tokens: int,
    in_vllm: bool,
    speed: bool,
    template_kwargs: Mapping[str, Any] | None,
    torch_mod: Any,
    f_mod: Any,
    transformers_mod: Any,
    kv_quant: str | None = None,
    adapter_path: Path | None = None,
) -> tuple[
    float,
    float,
    int,
    int,
    int,
    float,
    list[list[int]],
    list[str],
    list[bool],
    float | None,
    str | None,
    str | None,
]:
    """Isolated Pass 2 helper: score the quantized artifact against cached float16 reference
    logits in float32, run Transformers rollouts if vLLM is not used, and release every CUDA
    tensor and ``q_model`` BEFORE returning (and before any vLLM child process launches)."""
    from actuator.eval import quantized_longctx

    q_model = _load_hf_causal_lm(quantized_path, torch_mod, transformers_mod)
    adapter_handles: list[Any] = []
    adapter_tensors: list[Any] = []
    rotated: str | None = None
    observed_kv_dtype: str | None = None
    kld_sum = 0.0
    nll_q_sum = 0.0
    top1_matches = 0
    total_tokens = 0
    prefill_tokens = 0
    prefill_seconds = 0.0
    q_seqs: list[list[int]] = []
    q_texts: list[str] = []
    q_eos: list[bool] = []
    gen_tps: float | None = None
    try:
        if runtime == "torchao":
            observed_kv_dtype = quantized_longctx._validate_torchao_kv_quant(
                quantized_longctx._observed_model_dtype(q_model), kv_quant
            )
        if runtime == "vllm":
            rotated = _attach_online_transforms(q_model, quantized_path)
        if adapter_path is not None:
            if _has_packed_linear_without_weight(q_model):
                adapter_handles, adapter_tensors = _attach_inference_lora_hooks(
                    q_model, adapter_path, torch_mod
                )
            else:
                from peft import PeftModel

                q_model = PeftModel.from_pretrained(
                    q_model, str(adapter_path), is_trainable=False
                )
                q_model.eval()
        q_device = _model_input_device(q_model, torch_mod)
        for row_idx, (row_file, ids) in enumerate(saved_rows):
            ids_tensor = None
            outputs = None
            q_logits = None
            targets = None
            ref_shifted = None
            ref_logp = None
            q_logp = None
            p_ref = None
            kld_tok = None
            try:
                ids_tensor = torch_mod.tensor([ids], dtype=torch_mod.long, device=q_device)
                if speed and torch_mod.cuda.is_available():
                    torch_mod.cuda.synchronize()
                t0 = time.perf_counter()
                with torch_mod.inference_mode():
                    outputs = q_model(input_ids=ids_tensor[:, :-1])
                    q_logits = outputs.logits[0].float()
                if speed and torch_mod.cuda.is_available():
                    torch_mod.cuda.synchronize()
                t1 = time.perf_counter()
                prefill_tokens += len(ids) - 1
                prefill_seconds += max(0.0, t1 - t0)

                if not bool(torch_mod.isfinite(q_logits).all().item()):
                    raise ActuatorRefusal(
                        f"{_NOT_COMPARED}: quantized artifact {quantized_path.name} produced "
                        f"non-finite logits on evaluation row {row_idx}.",
                        code="runtime_failed",
                        facts={
                            "runtime": runtime,
                            "stage": "quantized",
                            "model": quantized_path.name,
                            "row": row_idx,
                        },
                    )
                logits_device = q_logits.device
                targets = ids_tensor[0, 1:].to(logits_device)
                ref_shifted = torch_mod.load(row_file, map_location="cpu", weights_only=True).to(
                    device=logits_device, dtype=torch_mod.float32
                )
                if not bool(torch_mod.isfinite(ref_shifted).all().item()):
                    raise ActuatorRefusal(
                        f"{_NOT_COMPARED}: cached reference logits were non-finite on evaluation "
                        f"row {row_idx}.",
                        code="runtime_failed",
                        facts={"runtime": runtime, "stage": "reference", "row": row_idx},
                    )
                with torch_mod.inference_mode():
                    ref_logp = f_mod.log_softmax(ref_shifted, dim=-1)
                    q_logp = f_mod.log_softmax(q_logits, dim=-1)
                    p_ref = ref_logp.exp()
                    kld_tok = (p_ref * (ref_logp - q_logp)).sum(dim=-1)
                    row_kld = float(kld_tok.sum().item())
                    row_nll_q = float(
                        (-q_logp.gather(-1, targets[:, None]).squeeze(-1)).sum().item()
                    )
                    row_top1 = int((ref_logp.argmax(dim=-1) == q_logp.argmax(dim=-1)).sum().item())
                if not (math.isfinite(row_kld) and math.isfinite(row_nll_q)):
                    raise ActuatorRefusal(
                        f"{_NOT_COMPARED}: quantized artifact {quantized_path.name} produced "
                        f"non-finite KLD or NLL on evaluation row {row_idx}.",
                        code="runtime_failed",
                        facts={
                            "runtime": runtime,
                            "stage": "quantized",
                            "model": quantized_path.name,
                            "row": row_idx,
                        },
                    )
                kld_sum += row_kld
                nll_q_sum += row_nll_q
                top1_matches += row_top1
                total_tokens += len(ids) - 1
            finally:
                del (
                    ids_tensor,
                    outputs,
                    q_logits,
                    targets,
                    ref_shifted,
                    ref_logp,
                    q_logp,
                    p_ref,
                    kld_tok,
                )
                try:
                    row_file.unlink()
                except OSError:
                    pass

        if not in_vllm and active_prompts:
            q_seqs, q_texts, q_eos, gen_tps = _torch_greedy_rollouts(
                q_model,
                tokenizer,
                active_prompts,
                rollout_tokens,
                torch_mod,
                speed=speed and runtime != "vllm",
                template_kwargs=template_kwargs,
            )
    finally:
        for h in adapter_handles:
            try:
                h.remove()
            except Exception:
                pass
        adapter_handles.clear()
        adapter_tensors.clear()
        del q_model
        _release_torch_cuda(torch_mod)
    return (
        kld_sum,
        nll_q_sum,
        top1_matches,
        total_tokens,
        prefill_tokens,
        prefill_seconds,
        q_seqs,
        q_texts,
        q_eos,
        gen_tps,
        rotated,
        observed_kv_dtype,
    )


def _judge_torch_or_vllm(
    quantized_path: Path,
    reference_path: Path,
    out_dir: Path,
    *,
    runtime: str,
    run_name: str | None,
    row_texts: Sequence[str],
    prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    eval_context: int,
    requested_context: int,
    kv_quant: str | None,
    rollout_tokens: int,
    max_rollout_prompts: int,
    max_kld_rows: int,
    speed: bool,
    verbose: bool,
    allocation: dict[str, Any] | None,
    rows: Sequence[Mapping[str, Any]] = (),
    adapter_path: Path | None = None,
    adapter_info: Mapping[str, Any] | None = None,
    adapter_rank: int | None = None,
) -> dict[str, Any]:
    """Sequential memory-safe paired KLD, ``divergence_at_32``, EOS sanity, and throughput for
    TorchAO and vLLM (compressed-tensors) artifacts.

    Reference NLL is computed directly in float32 before shift-normalized reference logits are
    cached to temporary disk in float16 (recorded as ``reference_logit_cache_dtype: "float16"``)
    for float32 KLD and top-1 agreement scoring against the quantized pass.
    """
    _require_torch_stack(runtime, kv_quant=kv_quant, has_adapter=adapter_path is not None)
    import torch
    import torch.nn.functional as F
    import transformers

    kld_texts = [t for t in row_texts if t.strip()][: max(1, int(max_kld_rows))]
    if not kld_texts:
        raise ActuatorRefusal(f"{_NOT_COMPARED}: no non-empty evaluation text was found.")
    active_prompts: list[str | list[dict[str, Any]]] = [
        [dict(t) for t in p] if isinstance(p, Sequence) and not isinstance(p, str) else str(p)
        for p in prompts
        if (p.strip() if isinstance(p, str) else bool(p))
    ][: max(1, int(max_rollout_prompts))]

    tokenizer = transformers.AutoTokenizer.from_pretrained(str(reference_path))
    template_kwargs: dict[str, Any] | None = None
    if any(not isinstance(p, str) for p in active_prompts):
        thinking = _rollout_thinking_for_tokenizer(tokenizer, rows)
        template_kwargs = {"enable_thinking": thinking} if thinking is not None else None

    ref_identity = _identity(reference_path, format_name="backend-native")
    quant_identity = _identity(quantized_path, format_name=runtime)
    # A vLLM checkpoint's replies and speed are measured in vLLM itself when it is installed,
    # for both models, so the two replies come from one engine; its logits for the divergence
    # of the whole distribution come from transformers, where compressed-tensors runs the same
    # quantized weights and activations. When kv_quant == "fp8" is explicitly requested, BOTH
    # reference and quantized rollouts MUST run in vLLM so the FP8 KV-cache effect is actually
    # measured; otherwise falling back to transformers with explicit notes remains allowed.
    installed = (
        runtime == "vllm" and bool(active_prompts) and importlib.util.find_spec("vllm") is not None
    )
    has_vllm = installed and torch.cuda.is_available()
    free = torch.cuda.mem_get_info()[0] if has_vllm else 0
    q_in_vllm = has_vllm and _fits_in_vllm(quantized_path, free)
    in_vllm = q_in_vllm and _fits_in_vllm(reference_path, free)

    if runtime == "vllm" and kv_quant == "fp8":
        if not active_prompts:
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: --kv-quant fp8 requires rollout prompts so vLLM's FP8 KV "
                f"cache is actually exercised.",
                code="eval_data_missing",
                facts={"runtime": "vllm", "kv_quant": "fp8"},
            )
        if not has_vllm:
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: --kv-quant fp8 requires vLLM on an NVIDIA CUDA GPU so the "
                f"FP8 KV cache is measured, and no CUDA GPU is available here.",
                code="hardware_unsupported",
                facts={"runtime": "vllm", "kv_quant": "fp8"},
            )
        if not q_in_vllm:
            need_gib = (_weights_bytes(quantized_path) + _VLLM_KV_FLOOR + _VLLM_OVERHEAD) / (1 << 30)
            free_gib = free / (1 << 30)
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: --kv-quant fp8 requires paired rollouts in vLLM so the FP8 "
                f"KV cache is measured, but {quantized_path.name} needs about {need_gib:.1f} GiB "
                f"and only {free_gib:.1f} GiB is free on this card.",
                code="out_of_memory",
                facts={
                    "runtime": "vllm",
                    "kv_quant": "fp8",
                    "device": "cuda",
                    "need_gib": round(need_gib, 2),
                    "gpu_gib": round(free_gib, 2),
                },
            )
        if not in_vllm:
            need_gib = (_weights_bytes(reference_path) + _VLLM_KV_FLOOR + _VLLM_OVERHEAD) / (1 << 30)
            free_gib = free / (1 << 30)
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: --kv-quant fp8 requires both the 16-bit reference "
                f"({reference_path.name}) and quantized artifact ({quantized_path.name}) to run "
                f"paired rollouts in vLLM so the FP8 KV-cache effect is actually measured, but "
                f"{reference_path.name} needs about {need_gib:.1f} GiB and only {free_gib:.1f} "
                f"GiB is free on this card.",
                code="out_of_memory",
                facts={
                    "runtime": "vllm",
                    "kv_quant": "fp8",
                    "device": "cuda",
                    "need_gib": round(need_gib, 2),
                    "gpu_gib": round(free_gib, 2),
                },
            )

    notes: list[str] = []
    note = None
    if runtime == "vllm" and active_prompts and not installed:
        note = (
            f"vLLM is not installed here, so the replies are compared in transformers and no "
            f"vLLM speed is measured ({install_command('vllm')} adds it)"
        )
    elif installed and not has_vllm:
        note = (
            "vLLM runs on an NVIDIA graphics card and none is visible here, so the replies are "
            "compared in transformers and no vLLM speed is measured"
        )
    elif has_vllm and not q_in_vllm:
        note = (
            f"{quantized_path.name} does not fit in vLLM on this card ({free / 2**30:.1f} GiB "
            f"free), so the replies are compared in transformers and no vLLM speed is measured"
        )
    elif q_in_vllm and not in_vllm:
        note = (
            f"the 16-bit reference does not fit in vLLM on this card ({free / 2**30:.1f} GiB "
            f"free), so both models' replies are compared in transformers; the speed is "
            f"{quantized_path.name}'s in vLLM"
        )
    if note:
        notes.append(note)
    disabled_kernels: tuple[str, ...] = ()
    if q_in_vllm and torch.cuda.get_device_capability()[0] >= 10 and _int8_activations(quantized_path):
        major, minor = torch.cuda.get_device_capability()
        disabled_kernels = (_CUTLASS_INT8,)
        notes.append(
            f"vLLM's CUTLASS INT8 kernel is not built for this card (compute capability "
            f"{major}.{minor}), so vLLM runs its Triton INT8 kernel here, as it serves "
            f"{quantized_path.name} with VLLM_DISABLED_KERNELS={_CUTLASS_INT8}; without that, "
            f"vLLM stops at startup on this card"
        )
    for line in notes:
        print(f"  note: {line}", file=sys.stderr, flush=True)
    end_ids = _end_ids(tokenizer, reference_path)

    rendered_prompts: list[str] = []
    prompt_id_lists: list[list[int]] = []
    max_model_len = 0
    if q_in_vllm:
        for p in active_prompts:
            text, templated = _render_rollout_prompt(
                tokenizer, p, template_kwargs=template_kwargs
            )
            rendered_prompts.append(text)
            prompt_id_lists.append(
                [int(t) for t in tokenizer(text, add_special_tokens=not templated)["input_ids"]]
            )
        longest = max(len(ids) for ids in prompt_id_lists)
        max_model_len = longest + int(rollout_tokens) + 8

    # Tokenize KLD rows up front and preflight temp disk space BEFORE loading 16-bit weights.
    tokenized_rows: list[tuple[int, list[int]]] = []
    for idx, text in enumerate(kld_texts):
        enc = tokenizer(
            text,
            truncation=True,
            max_length=eval_context,
            add_special_tokens=True,
        )
        ids = [int(t) for t in enc["input_ids"]]
        if len(ids) >= 2:
            tokenized_rows.append((idx, ids))
    if not tokenized_rows:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: evaluation rows held fewer than 2 tokens each."
        )
    vocab_size = _vocab_size_for_model(reference_path, tokenizer)

    with tempfile.TemporaryDirectory(
        prefix=".actuator-judge-", dir=out_dir, ignore_cleanup_errors=True
    ) as work_str:
        work = Path(work_str)
        _preflight_logit_cache_disk(
            work,
            total_tokens=sum(len(ids) - 1 for _, ids in tokenized_rows),
            vocab_size=vocab_size,
        )

        # Pass 1: 16-bit reference only (exact float32 reference NLL + compact shift-normalized
        # float16 logits cached to disk; all CUDA tensors & model released before returning).
        if verbose:
            print(f"  scoring 16-bit reference {reference_path.name} ({runtime})", flush=True)
        saved_rows, nll_ref_sum, ref_seqs, ref_texts, ref_eos = _run_torch_reference_pass(
            reference_path,
            tokenized_rows,
            work,
            runtime=runtime,
            tokenizer=tokenizer,
            active_prompts=active_prompts,
            rollout_tokens=rollout_tokens,
            in_vllm=in_vllm,
            template_kwargs=template_kwargs,
            torch_mod=torch,
            f_mod=F,
            transformers_mod=transformers,
        )
        if in_vllm:
            if verbose:
                print(f"  greedy replies of {reference_path.name} in vLLM", flush=True)
            ref_seqs, ref_texts, ref_eos, _, _ = _vllm_greedy_rollouts(
                reference_path,
                rendered_prompts,
                rollout_tokens,
                end_ids=end_ids,
                max_model_len=max_model_len,
                log_path=out_dir / "vllm-reference.log",
                prompt_token_ids=prompt_id_lists,
            )

        # Pass 2: quantized artifact only (all CUDA tensors & q_model freed BEFORE vLLM launches).
        if verbose:
            print(f"  judging {quantized_path.name} ({runtime})", flush=True)
        (
            kld_sum,
            nll_q_sum,
            top1_matches,
            total_tokens,
            prefill_tokens,
            prefill_seconds,
            q_seqs,
            q_texts,
            q_eos,
            gen_tps,
            rotated,
            observed_kv_dtype,
        ) = _run_torch_quantized_pass(
            quantized_path,
            saved_rows,
            runtime=runtime,
            tokenizer=tokenizer,
            active_prompts=active_prompts,
            rollout_tokens=rollout_tokens,
            in_vllm=in_vllm,
            speed=speed,
            template_kwargs=template_kwargs,
            torch_mod=torch,
            f_mod=F,
            transformers_mod=transformers,
            kv_quant=kv_quant,
            adapter_path=adapter_path,
        )
        if rotated is not None:
            notes.append(rotated)
            print(f"  note: {rotated}", file=sys.stderr, flush=True)

        vllm_prompt_tps: float | None = None
        if q_in_vllm and (in_vllm or speed):
            if verbose:
                what = "greedy replies" if in_vllm else "speed"
                print(f"  {what} of {quantized_path.name} in vLLM", flush=True)
            v_seqs, v_texts, v_eos, vllm_prompt_tps, gen_tps = _vllm_greedy_rollouts(
                quantized_path,
                rendered_prompts,
                rollout_tokens,
                end_ids=end_ids,
                max_model_len=max_model_len,
                log_path=out_dir / "vllm-quantized.log",
                kv_quant=kv_quant,
                speed=speed,
                disabled_kernels=disabled_kernels,
                prompt_token_ids=prompt_id_lists,
                adapter_path=adapter_path,
                adapter_rank=adapter_rank,
            )
            if in_vllm:
                q_seqs, q_texts, q_eos = v_seqs, v_texts, v_eos

    if total_tokens <= 0:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: zero tokens were scored for {quantized_path.name}.",
            code="runtime_failed",
            facts={"runtime": runtime, "model": quantized_path.name},
        )
    raw_kld_mean = kld_sum / total_tokens
    mean_nll_ref = nll_ref_sum / total_tokens
    mean_nll_q = nll_q_sum / total_tokens
    top_token_agreement = top1_matches / total_tokens
    if not all(
        math.isfinite(v)
        for v in (raw_kld_mean, mean_nll_ref, mean_nll_q, top_token_agreement)
    ):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: non-finite aggregate metrics encountered for {quantized_path.name}.",
            code="runtime_failed",
            facts={"runtime": runtime, "model": quantized_path.name},
        )
    kld_mean = max(0.0, raw_kld_mean)
    ppl_ref = math.exp(min(mean_nll_ref, 80.0))
    ppl_q = math.exp(min(mean_nll_q, 80.0))
    delta_ppl = ppl_q - ppl_ref
    if not all(math.isfinite(v) for v in (kld_mean, ppl_ref, ppl_q, delta_ppl)):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: non-finite perplexity metrics encountered for {quantized_path.name}.",
            code="runtime_failed",
            facts={"runtime": runtime, "model": quantized_path.name},
        )
    prompt_tps = (
        float(prefill_tokens / prefill_seconds)
        if speed and prefill_seconds > 0 and prefill_tokens > 0
        else None
    )
    if q_in_vllm:
        prompt_tps = vllm_prompt_tps
    elif runtime == "vllm":
        prompt_tps = gen_tps = None
    entry: dict[str, Any] = {
        "file": quantized_path.name,
        "artifact": quant_identity,
        "type": _detect_hf_quant_type(quantized_path, runtime),
        "kld_mean": kld_mean,
        "delta_ppl": delta_ppl,
        "top_token_agreement": top_token_agreement,
        "rows": len(saved_rows),
        "tokens_scored": total_tokens,
        "divergence_at_32": compute_rollout_divergence(
            ref_seqs, q_seqs, rollout_tokens=rollout_tokens
        ),
        "sanity": evaluate_rollout_sanity(
            ref_texts, q_texts, eos_ref=ref_eos, eos_quant=q_eos, rollout_tokens=rollout_tokens
        ),
    }
    entry["kld_engine"] = "transformers"
    entry["rollout_engine"] = "vllm" if in_vllm else "transformers"
    if speed:
        entry["prompt_tokens_per_second"] = prompt_tps
        entry["generated_tokens_per_second"] = gen_tps
        if q_in_vllm:
            entry["speed_note"] = (
                f"vLLM, all {len(active_prompts)} prompts in one batch: prefill of the prompts, "
                f"and the whole greedy reply including its prefill"
            )
        elif runtime == "vllm":
            entry["speed_note"] = f"not measured: {note}" if note else "not measured"
    if notes:
        entry["notes"] = notes

    document: dict[str, Any] = {
        "schema": SCHEMA,
        "runtime": runtime,
        "run": run_name,
        "reference": {
            "model": reference_path.name,
            "made": f"16-bit reference ({reference_path.name})",
            "artifact": ref_identity,
        },
        "reference_logit_cache_dtype": "float16",
        "rows": len(saved_rows),
        "context": eval_context,
        "eval_context": eval_context,
        "files": [entry],
    }
    if requested_context != eval_context:
        document["requested_context"] = requested_context
    if runtime == "torchao" and observed_kv_dtype is not None:
        document["kv_quant"] = observed_kv_dtype
    elif kv_quant is not None:
        document["kv_quant"] = kv_quant
    if allocation is not None:
        document["allocation"] = dict(allocation)
    if adapter_info is not None:
        document["adapter"] = dict(adapter_info)
    if active_prompts:
        chats = sum(1 for p in active_prompts if not isinstance(p, str))
        document["rollouts"] = {
            "prompts": len(active_prompts),
            "chat_template": chats,
            "text": len(active_prompts) - chats,
            "template_kwargs": template_kwargs,
        }

    _write_quantized_json(out_dir, document)
    return document


def judge_artifact(
    quantized_path: str | Path,
    *,
    reference_path: str | Path,
    out_dir: str | Path,
    runtime: str = "auto",
    run_dir: str | Path | None = None,
    data_file: str | Path | None = None,
    calibration_file: str | Path | None = None,
    kv_quant: str | int | None = None,
    context: int = CONTEXT,
    cpu_moe: int | None = None,
    rollout_tokens: int = 32,
    max_rollout_prompts: int = 16,
    max_kld_rows: int = 32,
    speed: bool = True,
    verbose: bool = True,
    tools_dir: Path | None = None,
    log: Path | None = None,
    allocation: dict[str, Any] | None = None,
    run_kld: bool = True,
    long_context: bool = False,
    long_context_lengths: Sequence[int] | None = None,
    needles_per_length: int = 3,
    agent_eval: bool = False,
    agent_envs: Sequence[str] | None = None,
    max_agent_tasks: int | None = None,
    vllm_base_url: str | None = None,
    adapter_path: str | Path | None = None,
    vocab_trim: Mapping[str, Any] | None = None,
    untrimmed_base: str | Path | None = None,
    kept_token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Unified cross-runtime quantized verdict across ``gguf``, ``mlx``, ``vllm``, and ``torchao``.

    Auto-detects ``runtime`` when ``runtime="auto"``, validates calibration/eval disjointness,
    caps the KLD window at :data:`MAX_KLD_CONTEXT` (2048), measures short-window KLD +
    ``delta_ppl`` + ``top_token_agreement`` + greedy ``divergence_at_32`` + EOS/repetition-loop
    ``sanity`` + throughput, optionally runs KV-matched ``long_context_recall`` and paired
    ``agent_verdict``, and writes a digest-verified ``quantized.json`` into ``out_dir``.
    """
    from actuator.eval import quantized_longctx

    q_path = Path(quantized_path).expanduser().absolute()
    ref_path = Path(reference_path).expanduser().absolute()
    out = Path(out_dir).expanduser().absolute()
    out.mkdir(parents=True, exist_ok=True)
    run_path = None if run_dir is None else Path(run_dir).expanduser().absolute()
    run_name = run_path.resolve().name if run_path is not None else None

    if not q_path.exists():
        raise ActuatorRefusal(f"{_NOT_COMPARED}: quantized artifact not found at {q_path}.")
    if not ref_path.exists():
        raise ActuatorRefusal(f"{_NOT_COMPARED}: reference model not found at {ref_path}.")
    ref_path = _unwrap_reference_dir(ref_path)

    chosen_runtime = str(runtime).strip().lower()
    if chosen_runtime == "auto":
        chosen_runtime = detect_runtime(q_path)
    elif chosen_runtime not in RUNTIMES:
        allowed = ", ".join(("auto", *RUNTIMES))
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: unknown runtime {runtime!r}; expected one of {{{allowed}}}."
        )

    eval_context = _safe_eval_context(context)
    norm_kv = _normalize_kv_quant(chosen_runtime, kv_quant)

    resolved_adapter: Path | None = None
    adapter_info: dict[str, Any] | None = None
    adapter_rank: int | None = None
    if adapter_path is not None:
        resolved_adapter, adapter_info, adapter_rank = _validate_and_inspect_adapter(adapter_path)
        if chosen_runtime != "vllm":
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: evaluating with a PEFT/EoRA adapter ({resolved_adapter}) is "
                f"supported only for runtime='vllm' (compressed-tensors), not runtime={chosen_runtime!r}. "
                "Refusing rather than silently scoring unrecovered weights.",
                code="compat_conflict",
                facts={
                    "runtime": chosen_runtime,
                    "adapter_path": str(resolved_adapter),
                },
            )
        if vllm_base_url is not None and str(vllm_base_url).strip():
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: cannot evaluate PEFT/EoRA adapter {resolved_adapter} against "
                f"an external vLLM server ({vllm_base_url}): Actuator cannot verify that the "
                "external server loaded this exact adapter. Omit vllm_base_url so Actuator "
                "starts a managed vLLM server with --lora-modules for this adapter.",
                code="compat_conflict",
                facts={
                    "runtime": chosen_runtime,
                    "vllm_base_url": str(vllm_base_url),
                    "adapter_path": str(resolved_adapter),
                },
            )
        adapter_rank = quantized_longctx.vllm_max_lora_rank(adapter_rank)

    resolved_lc_lengths: tuple[int, ...] | None = None
    if long_context:
        resolved_lc_lengths = quantized_longctx.resolve_long_context_lengths(
            long_context_lengths, max_context=int(context)
        )
    resolved_agent_envs: tuple[str, ...] | None = None
    if agent_eval:
        resolved_agent_envs = quantized_longctx.resolve_agent_envs(agent_envs)

    if chosen_runtime == "gguf":
        files = [q_path] if q_path.is_file() else sorted(q_path.glob("*.gguf"))
        if not files:
            raise ActuatorRefusal(f"{_NOT_COMPARED}: no .gguf files found in {q_path}.")
        eff_vocab_trim: Mapping[str, Any] | None = vocab_trim
        eff_kept_ids: Sequence[int] | None = kept_token_ids
        if eff_vocab_trim is None or eff_kept_ids is None:
            meta_dir = q_path.parent if q_path.is_file() else q_path
            meta_file = meta_dir / "vocab_trim_meta.json"
            if meta_file.is_file():
                try:
                    loaded_vt = json.loads(meta_file.read_text(encoding="utf-8"))
                    if isinstance(loaded_vt, Mapping):
                        if eff_vocab_trim is None:
                            eff_vocab_trim = {
                                k: v for k, v in loaded_vt.items() if k != "kept_token_ids"
                            }
                        if eff_kept_ids is None and isinstance(loaded_vt.get("kept_token_ids"), list):
                            eff_kept_ids = [int(i) for i in loaded_vt["kept_token_ids"]]
                except (OSError, ValueError, TypeError):
                    pass
        base_gguf = ref_path if ref_path.is_file() and ref_path.suffix.lower() == ".gguf" else None
        ref_hf = None if base_gguf is not None else ref_path
        return judge_export(
            run_path,
            files,
            base=base_gguf,
            reference_model=ref_hf,
            speed=speed,
            verbose=verbose,
            tools_dir=tools_dir,
            log=log,
            data_file=data_file,
            calibration_file=calibration_file,
            kv_quant=str(norm_kv) if norm_kv is not None else None,
            context=context,
            cpu_moe=cpu_moe,
            rollout_tokens=rollout_tokens,
            max_rollout_prompts=max_rollout_prompts,
            rollout_check=True,
            allocation=allocation,
            out_dir=out,
            base_given=base_gguf is not None,
            run_kld=run_kld,
            long_context=long_context,
            long_context_lengths=resolved_lc_lengths,
            needles_per_length=needles_per_length,
            agent_eval=agent_eval,
            agent_envs=resolved_agent_envs,
            max_agent_tasks=max_agent_tasks,
            vocab_trim=eff_vocab_trim,
            untrimmed_base=untrimmed_base,
            kept_token_ids=eff_kept_ids,
        )

    row_objs: list[dict[str, Any]] = []
    row_texts: list[str] = []
    prompts: list[str | list[dict[str, Any]]] = []
    if run_kld:
        row_objs, _, row_texts, prompts = _load_eval_rows(run_path, data_file, calibration_file)

    if chosen_runtime == "mlx":
        from actuator.adapters.mlx.eval import judge_quantized_mlx

        kv_bits = int(norm_kv) if norm_kv is not None else None
        if run_kld:
            kld_texts = [t for t in row_texts if t.strip()][: max(1, int(max_kld_rows))]
            active_prompts: list[str | list[dict[str, Any]]] = [
                p
                for p in prompts
                if (p.strip() if isinstance(p, str) else bool(p))
            ][: max(1, int(max_rollout_prompts))]
            template_kwargs: dict[str, Any] | None = None
            if any(not isinstance(p, str) for p in active_prompts):
                thinking = _rollout_thinking(ref_path, row_objs)
                template_kwargs = {"enable_thinking": thinking} if thinking is not None else None
            result = judge_quantized_mlx(
                ref_path,
                q_path,
                kld_texts,
                active_prompts,
                max_tokens_per_row=eval_context,
                rollout_tokens=rollout_tokens,
                kv_bits=kv_bits,
                speed=speed,
                template_kwargs=template_kwargs,
            )
            entry: dict[str, Any] = {
                "file": q_path.name,
                "artifact": _identity(q_path, format_name="mlx"),
                "type": result.get("type"),
                "kld_mean": result["kld_mean"],
                "delta_ppl": result["delta_ppl"],
                "top_token_agreement": result["top_token_agreement"],
                "rows": result["rows"],
                "tokens_scored": result["tokens_scored"],
                "divergence_at_32": result["divergence_at_32"],
                "sanity": result["sanity"],
            }
            if speed:
                entry["prompt_tokens_per_second"] = result.get("prompt_tokens_per_second")
                entry["generated_tokens_per_second"] = result.get("generated_tokens_per_second")
            document: dict[str, Any] = {
                "schema": SCHEMA,
                "runtime": "mlx",
                "run": run_name,
                "reference": {
                    "model": ref_path.name,
                    "made": f"16-bit MLX/HF reference ({ref_path.name})",
                    "artifact": _identity(ref_path, format_name="backend-native"),
                },
                "reference_logit_cache_dtype": result.get("reference_logit_cache_dtype", "float16"),
                "rows": result["rows"],
                "context": eval_context,
                "eval_context": eval_context,
                "files": [entry],
            }
            if active_prompts:
                chats = sum(1 for p in active_prompts if not isinstance(p, str))
                document["rollouts"] = {
                    "prompts": len(active_prompts),
                    "chat_template": chats,
                    "text": len(active_prompts) - chats,
                    "template_kwargs": result.get("template_kwargs", template_kwargs),
                }
        else:
            document = {
                "schema": SCHEMA,
                "runtime": "mlx",
                "run": run_name,
                "reference": {
                    "model": ref_path.name,
                    "made": f"16-bit MLX/HF reference ({ref_path.name})",
                    "artifact": _identity(ref_path, format_name="backend-native"),
                },
                "rows": 0,
                "context": eval_context,
                "eval_context": eval_context,
                "files": [
                    {
                        "file": q_path.name,
                        "artifact": _identity(q_path, format_name="mlx"),
                        "type": _detect_hf_quant_type(q_path, "mlx"),
                    }
                ],
            }
        if int(context) != eval_context:
            document["requested_context"] = int(context)
        if kv_bits is not None:
            document["kv_quant"] = kv_bits
        if allocation is not None:
            document["allocation"] = dict(allocation)
        if long_context:
            document["long_context_recall"] = quantized_longctx.evaluate_long_context_recall(
                q_path,
                runtime="mlx",
                reference_path=ref_path,
                long_context_lengths=resolved_lc_lengths,
                needles_per_length=needles_per_length,
                context=int(context),
                kv_quant=kv_bits,
                out_dir=out,
                verbose=verbose,
            )
        if agent_eval:
            document["agent_verdict"] = quantized_longctx.evaluate_agent_verdict(
                q_path,
                reference_path=ref_path,
                runtime="mlx",
                agent_envs=resolved_agent_envs,
                max_tasks_per_env=max_agent_tasks,
                context=int(context),
                kv_quant=kv_bits,
                out_dir=out,
                verbose=verbose,
            )
        _write_quantized_json(out, document)
        return document

    kv_norm_str = str(norm_kv) if norm_kv is not None else None
    if run_kld:
        document = _judge_torch_or_vllm(
            q_path,
            ref_path,
            out,
            runtime=chosen_runtime,
            run_name=run_name,
            row_texts=row_texts,
            prompts=prompts,
            eval_context=eval_context,
            requested_context=int(context),
            kv_quant=kv_norm_str,
            rollout_tokens=rollout_tokens,
            max_rollout_prompts=max_rollout_prompts,
            max_kld_rows=max_kld_rows,
            speed=speed,
            verbose=verbose,
            allocation=allocation,
            rows=row_objs,
            adapter_path=resolved_adapter,
            adapter_info=adapter_info,
            adapter_rank=adapter_rank,
        )
    else:
        document = {
            "schema": SCHEMA,
            "runtime": chosen_runtime,
            "run": run_name,
            "reference": {
                "model": ref_path.name,
                "made": f"16-bit reference ({ref_path.name})",
                "artifact": _identity(ref_path, format_name="backend-native"),
            },
            "rows": 0,
            "context": eval_context,
            "eval_context": eval_context,
            "files": [
                {
                    "file": q_path.name,
                    "artifact": _identity(q_path, format_name=chosen_runtime),
                    "type": _detect_hf_quant_type(q_path, chosen_runtime),
                }
            ],
        }
        if int(context) != eval_context:
            document["requested_context"] = int(context)
        if kv_norm_str is not None:
            document["kv_quant"] = kv_norm_str
        if allocation is not None:
            document["allocation"] = dict(allocation)
        if adapter_info is not None:
            document["adapter"] = dict(adapter_info)

    if long_context:
        document["long_context_recall"] = quantized_longctx.evaluate_long_context_recall(
            q_path,
            runtime=chosen_runtime,
            reference_path=ref_path,
            long_context_lengths=resolved_lc_lengths,
            needles_per_length=needles_per_length,
            context=int(context),
            kv_quant=kv_norm_str,
            vllm_base_url=vllm_base_url,
            adapter_path=resolved_adapter,
            max_lora_rank=adapter_rank,
            out_dir=out,
            verbose=verbose,
        )
        if chosen_runtime == "torchao" and document["long_context_recall"].get("kv_quant") is not None:
            document["kv_quant"] = document["long_context_recall"]["kv_quant"]
    if agent_eval:
        document["agent_verdict"] = quantized_longctx.evaluate_agent_verdict(
            q_path,
            reference_path=ref_path,
            runtime=chosen_runtime,
            agent_envs=resolved_agent_envs,
            max_tasks_per_env=max_agent_tasks,
            context=int(context),
            kv_quant=kv_norm_str,
            vllm_base_url=vllm_base_url,
            adapter_path=resolved_adapter,
            max_lora_rank=adapter_rank,
            out_dir=out,
            verbose=verbose,
        )
        if chosen_runtime == "torchao" and document["agent_verdict"].get("kv_quant") is not None:
            document["kv_quant"] = document["agent_verdict"]["kv_quant"]
    if not run_kld or long_context or agent_eval:
        _write_quantized_json(out, document)
    return document


if __name__ == "__main__":
    # ``python -m actuator.eval.quantized vllm-rollouts REQUEST.json RESULT.json``: the vLLM child of
    # :func:`_vllm_greedy_rollouts`, nothing else.
    if len(sys.argv) != 4 or sys.argv[1] != _VLLM_ROLLOUTS:
        raise SystemExit(f"usage: python -m actuator.eval.quantized {_VLLM_ROLLOUTS} REQUEST.json RESULT.json")
    _vllm_rollouts_child(Path(sys.argv[2]), Path(sys.argv[3]))
