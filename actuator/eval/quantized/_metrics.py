"""Metrics, grading, overlap checks, needle generation, and tool-call JSON probes for quantized eval."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.actuators.export import inspect_artifact
from actuator.actuators.quantize import kept_model
from actuator.audit.evidence import digest_file, write_with_digest
from actuator.errors import ActuatorRefusal
from actuator.eval.quantized._metrics_agent import (
    DEFAULT_AGENT_ENVS as DEFAULT_AGENT_ENVS,
    TOOL_CALL_JSON_PROBES as TOOL_CALL_JSON_PROBES,
    _AGENT_MAX_TOKENS as _AGENT_MAX_TOKENS,
    _TOOL_CALL_TAG_RE as _TOOL_CALL_TAG_RE,
    _TOOL_PROBE_SYSTEM as _TOOL_PROBE_SYSTEM,
    _agent_verdict_regressions as _agent_verdict_regressions,
    _assemble_agent_verdict as _assemble_agent_verdict,
    _mk_probe as _mk_probe,
    _normalize_env_messages as _normalize_env_messages,
    _run_agent_pass_via_chat_fn as _run_agent_pass_via_chat_fn,
    aggregate_paired_binary_verdict as aggregate_paired_binary_verdict,
    aggregate_tool_call_json_verdict as aggregate_tool_call_json_verdict,
    evaluate_quantized_strict_verdict as evaluate_quantized_strict_verdict,
    grade_tool_call_json_response as grade_tool_call_json_response,
    resolve_agent_envs as resolve_agent_envs,
)
from actuator.eval.quantized._metrics_needles import (
    DEFAULT_LONG_CONTEXT_LENGTHS as DEFAULT_LONG_CONTEXT_LENGTHS,
    DEFAULT_NEEDLE_DEPTHS as DEFAULT_NEEDLE_DEPTHS,
    DEFAULT_NEEDLES_PER_LENGTH as DEFAULT_NEEDLES_PER_LENGTH,
    MAX_LONG_CONTEXT_LENGTH as MAX_LONG_CONTEXT_LENGTH,
    MIN_LONG_CONTEXT_LENGTH as MIN_LONG_CONTEXT_LENGTH,
    _DEFAULT_CHARS_PER_TOKEN as _DEFAULT_CHARS_PER_TOKEN,
    _FILLER_PARAGRAPHS as _FILLER_PARAGRAPHS,
    _NEEDLE_MAX_TOKENS as _NEEDLE_MAX_TOKENS,
    NeedleCase as NeedleCase,
    _build_hf_token_counter as _build_hf_token_counter,
    _check_long_context_block as _check_long_context_block,
    _format_needle_user_message as _format_needle_user_message,
    _refine_needle_tokens as _refine_needle_tokens,
    _render_rollout_prompt as _render_rollout_prompt,
    _safe_token_count as _safe_token_count,
    evaluate_long_context_recall_status as evaluate_long_context_recall_status,
    generate_needle_cases as generate_needle_cases,
    grade_passkey_reply as grade_passkey_reply,
    resolve_long_context_lengths as resolve_long_context_lengths,
    summarize_long_context_results as summarize_long_context_results,
)
from actuator.runtime.llama_server import GGUF_KV_TYPES

SCHEMA = "actuator.quantized/v1"
QUANTIZED_FILE = "quantized.json"
CONTEXT = 512
MAX_KLD_CONTEXT = 2048
RUNTIMES = ("gguf", "mlx", "vllm", "torchao")
VLLM_KV_TYPES = frozenset({"f16", "bf16", "fp8", "auto"})
TORCHAO_KV_TYPES = frozenset({"f16", "bf16"})
MLX_KV_BITS = frozenset({4, 8})
_NOT_COMPARED = "The comparison with the full-size model did not run"


def _safe_eval_context(context: int) -> int:
    if not isinstance(context, int) or isinstance(context, bool) or context <= 0:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: context must be a positive integer, got {context!r}."
        )
    return max(128, min(context, MAX_KLD_CONTEXT))


def _vllm_kv_cache_dtype(kv_quant: str | None) -> str:
    if kv_quant is None:
        return "auto"
    val = str(kv_quant).strip().lower()
    if val in {"auto", "f16", "bf16"}:
        return "auto"
    if val == "fp8":
        return "fp8"
    raise ActuatorRefusal(
        (
            f"{_NOT_COMPARED}: vLLM KV-cache quantization accepts {{"
            f"{', '.join(sorted(VLLM_KV_TYPES))}}}, not {kv_quant!r}."
        ),
        code="compat_conflict",
        facts={"runtime": "vllm", "kv_quant": kv_quant},
    )


def _normalize_kv_quant(runtime: str, kv_quant: str | int | None) -> str | int | None:
    if kv_quant is None:
        return None
    if runtime == "gguf":
        val = str(kv_quant).strip().lower()
        if val not in GGUF_KV_TYPES:
            raise ActuatorRefusal(
                (
                    f"{_NOT_COMPARED}: GGUF KV-cache quantization accepts {{"
                    f"{', '.join(sorted(GGUF_KV_TYPES))}}}, not {kv_quant!r}."
                ),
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
                (
                    f"{_NOT_COMPARED}: MLX KV-cache quantization accepts 4 or 8 bits, not "
                    f"{kv_quant!r}."
                ),
                code="compat_conflict",
                facts={"runtime": "mlx", "kv_quant": kv_quant},
            ) from exc
        if bits not in MLX_KV_BITS:
            raise ActuatorRefusal(
                (
                    f"{_NOT_COMPARED}: MLX KV-cache quantization accepts 4 or 8 bits, not "
                    f"{kv_quant!r}."
                ),
                code="compat_conflict",
                facts={"runtime": "mlx", "kv_quant": kv_quant},
            )
        return bits
    if runtime == "vllm":
        return _vllm_kv_cache_dtype(str(kv_quant))
    if runtime == "torchao":
        val = str(kv_quant).strip().lower()
        if val not in TORCHAO_KV_TYPES:
            raise ActuatorRefusal(
                (
                    f"{_NOT_COMPARED}: TorchAO KV-cache dtype accepts {{"
                    f"{', '.join(sorted(TORCHAO_KV_TYPES))}}}, not {kv_quant!r}."
                ),
                code="compat_conflict",
                facts={"runtime": "torchao", "kv_quant": kv_quant},
            )
        return val
    raise ActuatorRefusal(f"{_NOT_COMPARED}: unknown runtime {runtime!r}.")


def _write_quantized_json(out_dir: Path, document: Mapping[str, Any]) -> None:
    try:
        encoded = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    except ValueError as exc:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: quantized evaluation produced non-finite values ({exc}).",
            code="runtime_failed",
            facts={"runtime": document.get("runtime")},
        ) from exc
    write_with_digest(out_dir / QUANTIZED_FILE, encoded.encode("utf-8"))


def compute_kld_metrics(
    ref_logprobs: Sequence[Sequence[float]],
    quant_logprobs: Sequence[Sequence[float]],
    target_ids: Sequence[int],
) -> dict[str, Any]:
    n = len(ref_logprobs)
    if n == 0 or len(quant_logprobs) != n or len(target_ids) != n:
        raise ValueError(
            "ref_logprobs, quant_logprobs, and target_ids must be non-empty and equal length"
        )
    kld_terms = []
    nll_ref_terms = []
    nll_q_terms = []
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
        r_m = max(r_vec)
        q_m = max(q_vec)
        r_lse = r_m + math.log(math.fsum(math.exp(v - r_m) for v in r_vec))
        q_lse = q_m + math.log(math.fsum(math.exp(v - q_m) for v in q_vec))
        r_lp = [v - r_lse for v in r_vec]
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
        top_matches += int(
            max(range(len(r_lp)), key=r_lp.__getitem__)
            == max(range(len(q_lp)), key=q_lp.__getitem__)
        )
    kld_mean = max(0.0, math.fsum(kld_terms) / n)
    ppl_ref = math.exp(min(math.fsum(nll_ref_terms) / n, 80.0))
    ppl_quant = math.exp(min(math.fsum(nll_q_terms) / n, 80.0))
    delta_ppl = ppl_quant - ppl_ref
    top_agr = top_matches / n
    if not all(math.isfinite(v) for v in (kld_mean, ppl_ref, ppl_quant, delta_ppl, top_agr)):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: non-finite metrics during KLD scoring.", code="runtime_failed"
        )
    return {
        "kld_mean": kld_mean,
        "delta_ppl": delta_ppl,
        "ppl_ref": ppl_ref,
        "ppl_quant": ppl_quant,
        "top_token_agreement": top_agr,
        "tokens_scored": n,
    }


def compute_rollout_divergence(
    ref_token_seqs: Sequence[Sequence[int]],
    quant_token_seqs: Sequence[Sequence[int]],
    *,
    rollout_tokens: int = 32,
) -> dict[str, Any]:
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
    exact = 0
    rates = []
    lengths = []
    first_divs = []
    for rr, qr in zip(ref_token_seqs[:n], quant_token_seqs[:n], strict=True):
        r_seq = [int(t) for t in rr[:cap]]
        q_seq = [int(t) for t in qr[:cap]]
        prefix = 0
        while prefix < min(len(r_seq), len(q_seq)) and r_seq[prefix] == q_seq[prefix]:
            prefix += 1
        lengths.append(prefix)
        if r_seq == q_seq:
            exact += 1
            rates.append(1.0)
        else:
            first_divs.append(prefix)
            rates.append(prefix / max(len(r_seq), len(q_seq), 1))
    return {
        "n_prompts": n,
        "rollout_tokens": cap,
        "exact_match_rate": exact / n,
        "token_match_rate_32": math.fsum(rates) / n,
        "mean_first_divergent_token": (math.fsum(first_divs) / len(first_divs))
        if first_divs
        else None,
        "mean_prefix_tokens": math.fsum(lengths) / n,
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
    eos_r = list(eos_ref[:n]) if (eos_ref is not None and len(eos_ref) >= n) else None
    eos_q = list(eos_quant[:n]) if (eos_quant is not None and len(eos_quant) >= n) else None
    full_eos = int(rollout_tokens) >= 128 or (eos_r is not None and all(eos_r))
    report = check_generation_sanity(
        ref_texts[:n],
        quant_texts[:n],
        eos_base=eos_r if full_eos else None,
        eos_trained=eos_q if full_eos else None,
    )
    warnings = list(report.warnings)
    if not full_eos and eos_r is not None and eos_q is not None:
        ref_stops = sum(1 for f in eos_r if f)
        dropped = sum(1 for r, q in zip(eos_r, eos_q, strict=True) if r and not q)
        if ref_stops >= 3 and dropped >= max(2, math.ceil(0.5 * ref_stops)):
            warnings.append(
                (
                    f"quantized model failed to emit EOS on {dropped} of {ref_stops} prompts "
                    "where the 16-bit reference stopped cleanly"
                )
            )
    return {
        "passed": not warnings,
        "warnings": warnings,
        "n_examples": report.n_examples,
        "eos_rate_ref": (sum(1 for f in eos_r if f) / n)
        if eos_r is not None
        else report.eos_rate_base,
        "eos_rate_quant": (sum(1 for f in eos_q if f) / n)
        if eos_q is not None
        else report.eos_rate_trained,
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
    from actuator.data.rows import validate
    from actuator.eval import heldout

    try:
        return {
            " ".join(heldout.row_text(r).split())
            for r in validate(path).rows
            if heldout.row_text(r).strip()
        }
    except ActuatorRefusal:
        return {
            " ".join(ln.split())
            for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip()
        }


def check_calibration_eval_overlap(
    calibration_file: str | Path | None,
    data_file: str | Path | None = None,
    *,
    eval_rows: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    if calibration_file is None:
        return
    cal_path = Path(calibration_file).expanduser()
    if data_file is not None and cal_path.resolve() == Path(data_file).expanduser().resolve():
        raise ActuatorRefusal(
            (
                f"{_NOT_COMPARED}: calibration_file and data_file point to the same file ("
                f"{data_file})."
            ),
            code="calibration_eval_overlap",
            facts={"calibration_file": str(cal_path), "data_file": str(data_file)},
        )
    if not cal_path.is_file():
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: calibration_file not found at {cal_path}.",
            code="calibration_data_missing",
            facts={"calibration_file": str(cal_path)},
        )
    try:
        cal_digest = digest_file(cal_path)
    except OSError as exc:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: calibration_file at {cal_path} could not be read ({exc}).",
            code="calibration_data_missing",
            facts={"calibration_file": str(cal_path), "error": str(exc)},
        ) from exc
    if (
        data_file is not None
        and Path(data_file).expanduser().is_file()
        and cal_digest == digest_file(Path(data_file).expanduser())
    ):
        raise ActuatorRefusal(
            (
                f"{_NOT_COMPARED}: calibration_file ({cal_path.name}) and data_file ("
                f"{Path(data_file).name}) have identical contents."
            ),
            code="calibration_eval_overlap",
            facts={"calibration_file": str(cal_path), "data_file": str(data_file)},
        )
    from actuator.eval import heldout

    eval_texts = (
        {" ".join(heldout.row_text(r).split()) for r in eval_rows if heldout.row_text(r).strip()}
        if eval_rows is not None
        else (
            _normalized_row_texts(Path(data_file).expanduser())
            if (data_file is not None and Path(data_file).expanduser().is_file())
            else set()
        )
    )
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
            (
                f"{_NOT_COMPARED}: calibration_file ({cal_path.name}) overlaps with "
                f"evaluation data on {len(overlap)} example(s)."
            ),
            code="calibration_eval_overlap",
            facts={
                "calibration_file": str(cal_path),
                "data_file": str(data_file) if data_file else None,
                "overlap_rows": len(overlap),
            },
        )


def _rollout_question(row: Mapping[str, Any]) -> str | list[dict[str, Any]]:
    from actuator.eval import heldout

    if "messages" in row or "prompt" in row:
        asked = heldout.question(row)
        if (isinstance(asked, list)) and (asked):
            return [dict(turn) for turn in asked]
    if "prompt" in row or "messages" in row:
        text = heldout.prompt_text(row).strip()
        if text:
            return text
    raw = heldout.row_text(row).strip()
    words = raw.split()
    return raw if len(words) <= 8 else " ".join(words[: max(6, min(48, len(words) // 2))])


def _rollout_thinking_for_tokenizer(
    tokenizer: Any, rows: Sequence[Mapping[str, Any]]
) -> bool | None:
    try:
        from actuator.adapters.trl.appliance import _scan_chat_reasoning, reads_thinking
    except ImportError:
        return None
    if not reads_thinking(getattr(tokenizer, "chat_template", None)):
        return None
    has_chat, has_reasoning = _scan_chat_reasoning(tokenizer, rows)
    return False if has_chat and not has_reasoning else None


def _rollout_thinking(model_dir: Path | None, rows: Sequence[Mapping[str, Any]]) -> bool | None:
    if (
        model_dir is None
        or not (model_dir / "tokenizer_config.json").is_file()
        or importlib.util.find_spec("transformers") is None
    ):
        return None
    try:
        from transformers import AutoTokenizer

        return _rollout_thinking_for_tokenizer(AutoTokenizer.from_pretrained(str(model_dir)), rows)
    except (OSError, ValueError):
        return None


def _load_eval_rows(
    run_dir: Path | None, data_file: str | Path | None, calibration_file: str | Path | None = None
) -> tuple[list[dict[str, Any]], str, list[str], list[str | list[dict[str, Any]]]]:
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

        dataset: Any = (
            read_receipt(run_dir)["run"].get("dataset")
            if (run_dir / "receipt.json").is_file()
            else (
                str(run_dir / "data" / "train.jsonl")
                if (run_dir / "data" / "train.jsonl").is_file()
                else None
            )
        )
        found = heldout.unseen(dataset)
        if found is None:
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: run's data ({dataset}) was not split by Actuator."
            )
        rows = found[1]
        check_calibration_eval_overlap(calibration_file, eval_rows=rows)
    else:
        raise ActuatorRefusal(
            (
                f"{_NOT_COMPARED}: pass either a training run directory with a held-out split "
                "or --data FILE."
            )
        )
    row_texts = [heldout.row_text(r) for r in rows]
    prompts = [
        q
        for q in (_rollout_question(r) for r in rows)
        if (q.strip() if isinstance(q, str) else bool(q))
    ]
    return rows, "\n\n".join(row_texts) + "\n", row_texts, prompts


def detect_runtime(quantized_path: str | Path) -> str:
    path = Path(quantized_path).expanduser()
    if not path.exists():
        raise ActuatorRefusal(f"{_NOT_COMPARED}: quantized artifact not found at {path}.")
    if path.is_file():
        if path.suffix.lower() == ".gguf":
            return "gguf"
        raise ActuatorRefusal(
            (
                f"{_NOT_COMPARED}: cannot detect runtime for file {path.name}; expected a "
                ".gguf file or model directory."
            )
        )
    if list(path.glob("*.gguf")):
        return "gguf"
    cfg_path = path / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ActuatorRefusal(f"{_NOT_COMPARED}: could not read {cfg_path}: {exc}") from exc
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
        (
            f"{_NOT_COMPARED}: could not detect a quantized runtime (gguf, mlx, vllm, or "
            f"torchao) from {path}."
        )
    )


def _identity(path: Path, *, format_name: str = "gguf") -> dict[str, Any]:
    return {**inspect_artifact(path, format_name=format_name).as_dict(), "path": path.name}


def _unwrap_reference_dir(path: Path) -> Path:
    if (
        path.is_dir()
        and not (path / "config.json").is_file()
        and not (path / "adapter_config.json").is_file()
    ):
        found = kept_model(path)
        if found is not None:
            return found[0]
    return path


def _detect_hf_quant_type(model_dir: Path, runtime: str) -> str:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return runtime
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return runtime
    qcfg = cfg.get("quantization_config")
    if isinstance(qcfg, Mapping):
        groups = qcfg.get("config_groups")
        if (isinstance(groups, Mapping)) and (groups):
            first = next(iter(groups.values()))
            if isinstance(first, Mapping):
                w = first.get("weights") or {}
                a = first.get("input_activations") or {}
                wb = w.get("num_bits")
                wt = w.get("type")
                ab = a.get("num_bits") if isinstance(a, Mapping) else None
                if wb and ab:
                    return f"{wt or 'q'}{wb}a{ab}"
                if wb:
                    return f"{wt or 'q'}{wb}"
        qt = qcfg.get("quant_type")
        if isinstance(qt, Mapping):
            if qt.get("_type"):
                return str(qt["_type"])
            names = sorted(
                {str(v["_type"]) for v in qt.values() if isinstance(v, Mapping) and v.get("_type")}
            )
            if names:
                return "+".join(names)
        if qt:
            return str(qt)
        if qcfg.get("quant_method"):
            return str(qcfg["quant_method"])
    else:
        dt = (
            cfg.get("dtype")
            or cfg.get("torch_dtype")
            or (
                (cfg.get("text_config") or {}).get("dtype")
                if isinstance(cfg.get("text_config"), Mapping)
                else None
            )
        )
        if isinstance(dt, str) and dt:
            return dt
    return runtime


def _validate_and_inspect_adapter(adapter_path: str | Path) -> tuple[Path, dict[str, Any], int]:
    p = Path(adapter_path).expanduser().absolute()
    cfg_path = p / "adapter_config.json"
    if not p.is_dir() or not cfg_path.is_file() or not list(p.glob("*.safetensors")):
        raise ActuatorRefusal(
            (
                f"{_NOT_COMPARED}: invalid adapter directory {p} (needs adapter_config.json "
                "and *.safetensors)."
            ),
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
    rank = 64
    if "r" in cfg:
        raw_r = cfg["r"]
        if not isinstance(raw_r, int) or isinstance(raw_r, bool) or raw_r < 1:
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: {cfg_path} declares invalid rank r={raw_r!r}.",
                code="compat_conflict",
                facts={"adapter_path": str(p), "adapter_rank": raw_r},
            )
        rank = int(raw_r)
    info: dict[str, Any] = {
        "path": str(p),
        "sha256": inspect_artifact(p, format_name="adapter").digest,
        "rank": rank,
    }
    if (p / "eora_receipt.json").is_file():
        info["method"] = "eora"
    return p, info, rank


def _short_chunks(text: str, max_chars: int = 512) -> list[str]:
    return [
        line[pos : pos + max_chars]
        for line in text.splitlines()
        if line
        for pos in range(0, len(line), max_chars)
    ]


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
    import shlex
    from actuator.compress import vocab_trim

    keep_set = {int(t) for t in kept_token_ids}
    tok_meta = vocab_trim.read_gguf_tokenizer(untrimmed_base)
    family = vocab_trim.tokenizer_family(tok_meta, untrimmed_base)
    tok_bin = vocab_trim._locate_llama_tokenize(tools_dir)
    if tok_bin is not None:

        def _tok(model: Path) -> list[int] | None:
            use_ne = vocab_trim._supports_no_escape_flag(tok_bin)
            cmd = [
                str(tok_bin),
                "-m",
                str(model),
                "-f",
                str(corpus),
                "--ids",
                "--no-bos",
                *(["--no-escape"] if use_ne else []),
            ]
            done = subprocess.run(
                cmd, capture_output=True, text=True, errors="replace", check=False, cwd=cwd
            )
            if done.returncode != 0 and use_ne and "--no-escape" in (done.stderr or "").lower():
                vocab_trim._LLAMA_TOKENIZE_NO_ESCAPE_SUPPORT[str(tok_bin)] = False
                done = subprocess.run(
                    cmd[:-1], capture_output=True, text=True, errors="replace", check=False, cwd=cwd
                )
            if log is not None:
                with log.open("a", encoding="utf-8") as fh:
                    fh.write(f"$ {shlex.join(cmd)}\n{done.stderr}")
            if done.returncode != 0:
                return None
            raw = done.stdout.strip()
            s = raw.rfind("[")
            e = raw.rfind("]")
            if s == -1 or e <= s:
                return None
            try:
                parsed = json.loads(raw[s : e + 1])
                return (
                    parsed
                    if isinstance(parsed, list)
                    and all(isinstance(i, int) and not isinstance(i, bool) for i in parsed)
                    else None
                )
            except ValueError:
                return None

        orig_ids = _tok(untrimmed_base)
        trim_ids = _tok(trimmed_base)
        if orig_ids and trim_ids is not None:
            b = len(orig_ids)
            a = len(trim_ids)
            drp = sum(1 for t in orig_ids if t not in keep_set)
            ub = set(orig_ids)
            return {
                "unseen_tokens_before": b,
                "unseen_tokens_after": a,
                "unseen_dropped_tokens": drp,
                "unseen_dropped_token_rate": round(drp / b, 6),
                "unseen_token_coverage": round((b - drp) / b, 6),
                "unseen_token_inflation": round(a / b, 6),
                "unseen_unique_tokens_before": len(ub),
                "unseen_unique_tokens_dropped": sum(1 for t in ub if t not in keep_set),
                "coverage_method": "llama-tokenize",
                "tokenizer_family": family,
            }
    if tok_meta.model.strip().lower() not in ("gpt2", "bpe"):
        return {
            "coverage_method": "unavailable",
            "tokenizer_family": family,
            "coverage_note": f"llama-tokenize is required for {tok_meta.model!r} ({family}).",
        }
    chunks = _short_chunks(text)
    oc = vocab_trim.count_tokens_from_texts(untrimmed_base, chunks)
    tc = vocab_trim.count_tokens_from_texts(trimmed_base, chunks)
    b = sum(oc.values())
    if b <= 0:
        return {}
    a = sum(tc.values())
    drp = sum(c for t, c in oc.items() if t not in keep_set)
    return {
        "unseen_tokens_before": b,
        "unseen_tokens_after": a,
        "unseen_dropped_tokens": drp,
        "unseen_dropped_token_rate": round(drp / b, 6),
        "unseen_token_coverage": round((b - drp) / b, 6),
        "unseen_token_inflation": round(a / b, 6),
        "unseen_unique_tokens_before": len(oc),
        "unseen_unique_tokens_dropped": sum(1 for t in oc if t not in keep_set),
        "coverage_method": "vocab_trim_bpe",
        "tokenizer_family": family,
    }


def _aggregate_rollout_speed(timings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    pn = sum(int(t.get("prompt_n") or 0) for t in timings)
    pm = sum(float(t.get("prompt_ms") or 0.0) for t in timings)
    gn = sum(int(t.get("predicted_n") or 0) for t in timings)
    gm = sum(float(t.get("predicted_ms") or 0.0) for t in timings)
    pr = [
        float(t["prompt_per_second"])
        for t in timings
        if t.get("prompt_per_second") is not None and math.isfinite(float(t["prompt_per_second"]))
    ]
    gr = [
        float(t["predicted_per_second"])
        for t in timings
        if t.get("predicted_per_second") is not None
        and math.isfinite(float(t["predicted_per_second"]))
    ]
    return {
        "prompt_tokens_per_second": (pn / (pm / 1000.0))
        if (pn > 0 and pm > 0.0)
        else ((math.fsum(pr) / len(pr)) if pr else None),
        "generated_tokens_per_second": (gn / (gm / 1000.0))
        if (gn > 0 and gm > 0.0)
        else ((math.fsum(gr) / len(gr)) if gr else None),
        "prompt_tokens": pn,
        "generated_tokens": gn,
    }
