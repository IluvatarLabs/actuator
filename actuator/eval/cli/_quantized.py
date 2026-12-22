"""Quantized artifact evaluation (``actuator eval --eval quantized[,long-context,agent-env]``)."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

_QUANTIZED_EXTRAS = frozenset({"long-context", "agent-env"})


def _parse_long_context_lengths(raw: str | None) -> tuple[int, ...] | None:
    if raw is None:
        return None
    parts = [part.strip() for part in str(raw).split(",") if part.strip()]
    if not parts:
        raise ActuatorRefusal(
            (
                "--long-context-lengths requires a comma-separated list of positive integers "
                "(for example 4096,16384,32768)."
            )
        )
    try:
        return tuple(int(part) for part in parts)
    except ValueError as exc:
        raise ActuatorRefusal(f"--long-context-lengths expects integers: {exc}") from exc


def _parse_agent_envs(raw: str | None) -> tuple[str, ...] | None:
    if raw is None:
        return None
    parts = [part.strip() for part in str(raw).split(",") if part.strip()]
    if not parts:
        raise ActuatorRefusal(
            (
                "--agent-envs requires at least one environment name (for example "
                "json-schema,format-follow)."
            )
        )
    return tuple(parts)


def _opt_int(args: argparse.Namespace, name: str, default: int) -> int:
    return default if (raw := getattr(args, name, None)) is None else int(raw)


def _active_quantized_flags(args: argparse.Namespace) -> list[str]:
    return [
        flag
        for flag, active in (
            ("--runtime", getattr(args, "runtime", "auto") not in (None, "auto")),
            ("--kv-quant", getattr(args, "kv_quant", None) is not None),
            ("--context", getattr(args, "context", 512) not in (None, 512)),
            ("--cpu-moe", getattr(args, "cpu_moe", None) is not None),
            ("--calibration-data", getattr(args, "calibration_data", None) is not None),
            ("--rollout-tokens", getattr(args, "rollout_tokens", 32) not in (None, 32)),
            ("--max-rollout-prompts", getattr(args, "max_rollout_prompts", 16) not in (None, 16)),
            ("--long-context-lengths", getattr(args, "long_context_lengths", None) is not None),
            ("--needles-per-length", getattr(args, "needles_per_length", 3) not in (None, 3)),
            ("--agent-envs", getattr(args, "agent_envs", None) is not None),
            ("--max-agent-tasks", getattr(args, "max_agent_tasks", None) is not None),
            ("--adapter", getattr(args, "adapter", None) is not None),
        )
        if active
    ]


def _validate_quantized_args(
    args: argparse.Namespace, *, long_context: bool = False, agent_eval: bool = False
) -> None:
    if args.against is None or args.out is None:
        raise ActuatorRefusal(
            (
                "--eval quantized compares a quantized artifact against its 16-bit reference "
                "and writes quantized.json: give both --against BASE and --out DIR. Nothing "
                "was judged."
            )
        )
    unsupported = [
        flag
        for flag, active in (
            ("--device", getattr(args, "device", None) is not None),
            ("--dtype", getattr(args, "dtype", None) is not None),
            ("--tokenizer", getattr(args, "tokenizer", None) is not None),
            ("--batch-size", getattr(args, "batch_size", None) is not None),
            ("--chat-template", bool(getattr(args, "chat_template", False))),
            ("--max-new-tokens", getattr(args, "max_new_tokens", 24) not in (None, 24)),
            ("--kv-cache", getattr(args, "kv_cache", None) is not None),
        )
        if active
    ]
    if unsupported:
        names = ", ".join(unsupported)
        verb = "is" if len(unsupported) == 1 else "are"
        raise ActuatorRefusal(
            (
                f"With --eval quantized, {names} {verb} not supported (use --runtime, "
                "--kv-quant, --context, --rollout-tokens, --max-rollout-prompts, "
                f"--long-context-lengths, and --agent-envs instead). Drop {names}. Nothing "
                "was judged."
            ),
            code="setting_unknown",
            facts={"settings": unsupported},
        )
    lc_only = [
        f
        for f, on in (
            ("--long-context-lengths", getattr(args, "long_context_lengths", None) is not None),
            ("--needles-per-length", getattr(args, "needles_per_length", 3) not in (None, 3)),
        )
        if on
    ]
    if not long_context and lc_only:
        raise ActuatorRefusal(
            (
                f"{', '.join(lc_only)} require `long-context` in --eval (for example --eval "
                "quantized,long-context). Nothing was judged."
            ),
            code="setting_unknown",
            facts={"settings": lc_only},
        )
    ag_only = [
        f
        for f, on in (
            ("--agent-envs", getattr(args, "agent_envs", None) is not None),
            ("--max-agent-tasks", getattr(args, "max_agent_tasks", None) is not None),
        )
        if on
    ]
    if not agent_eval and ag_only:
        raise ActuatorRefusal(
            (
                f"{', '.join(ag_only)} require `agent-env` in --eval (for example --eval "
                "quantized,agent-env). Nothing was judged."
            ),
            code="setting_unknown",
            facts={"settings": ag_only},
        )
    rtok = _opt_int(args, "rollout_tokens", 32)
    if rtok <= 0:
        raise ActuatorRefusal(
            f"--rollout-tokens must be a positive integer, got {rtok}. Nothing was judged.",
            code="setting_unknown",
            facts={"rollout_tokens": rtok},
        )
    mrp = _opt_int(args, "max_rollout_prompts", 16)
    if mrp <= 0:
        raise ActuatorRefusal(
            f"--max-rollout-prompts must be a positive integer, got {mrp}. Nothing was judged.",
            code="setting_unknown",
            facts={"max_rollout_prompts": mrp},
        )


def _enforce_quantized_strict_gate(
    doc: dict[str, Any], raw_artifact: str, *, long_context: bool, agent_eval: bool = False
) -> None:
    from actuator.eval.quantized._metrics import evaluate_quantized_strict_verdict

    verdict = evaluate_quantized_strict_verdict(
        doc,
        artifact_label=raw_artifact,
        require_long_context=long_context,
        require_agent_eval=agent_eval,
    )
    if verdict["passed"]:
        return
    raise ActuatorRefusal(
        f"Strict gate blocked export: {'; '.join(verdict['reasons'])}.",
        code="refused",
        facts={
            "strict_gate": True,
            "failed_files": [n for n, _ in verdict["failed_sanity"]],
            "warnings": [w for _, ws in verdict["failed_sanity"] for w in ws],
            "agent_regressions": verdict["agent_regressions"],
            "long_context_failures": verdict["long_context_failures"],
            "long_context_indeterminate": verdict["long_context_indeterminate"],
        },
    )


def _render_lc_and_agent(lc_doc: Any, agent_doc: Any, *, indent: str = "  ") -> None:
    if isinstance(lc_doc, dict):
        ref_part = (
            f" (ref {lc_doc['reference_overall_recall']:.1%})"
            if isinstance(lc_doc.get("reference_overall_recall"), (int, float))
            else ""
        )
        print(
            (
                f"{indent}long-context recall: {lc_doc.get('overall_passed', 0)}/"
                f"{lc_doc.get('overall_total', 0)} ("
                f"{float(lc_doc.get('overall_recall', 0.0)):.1%}){ref_part}"
            )
        )
        for row in lc_doc.get("lengths") or ():
            if not isinstance(row, dict):
                continue
            tps = [
                *(
                    [f"prefill {row['prompt_tok_s']:.1f} tok/s"]
                    if isinstance(row.get("prompt_tok_s"), (int, float))
                    else []
                ),
                *(
                    [f"decode {row['gen_tok_s']:.1f} tok/s"]
                    if isinstance(row.get("gen_tok_s"), (int, float))
                    else []
                ),
            ]
            if not tps and isinstance(row.get("end_to_end_tok_s"), (int, float)):
                tps.append(f"end-to-end {row['end_to_end_tok_s']:.1f} tok/s")
            tok_note = (
                f" [actual {row['actual_prompt_tokens']:,} tok]"
                if isinstance(row.get("actual_prompt_tokens"), int)
                else (" [estimated tok]" if row.get("tokens_measured") is False else "")
            )
            tps_s = f" ({', '.join(tps)})" if tps else ""
            print(
                (
                    f"{indent}  ctx {row['context']:,}{tok_note}: {row['passed']}/"
                    f"{row['total']} ({float(row['recall']):.1%}){tps_s}"
                )
            )
    if isinstance(agent_doc, dict):
        tc = agent_doc.get("tool_call_json") or {}
        if isinstance(tc, dict) and tc.get("total"):
            print(
                (
                    f"{indent}agent tool-call JSON: valid "
                    f"{float(tc.get('ref_valid_json_rate', 0.0)):.1%} -> "
                    f"{float(tc.get('quant_valid_json_rate', 0.0)):.1%} (p="
                    f"{float(tc.get('valid_json_p_value', 1.0)):.4g}), schema "
                    f"{float(tc.get('ref_schema_adherence_rate', 0.0)):.1%} -> "
                    f"{float(tc.get('quant_schema_adherence_rate', 0.0)):.1%} (p="
                    f"{float(tc.get('schema_adherence_p_value', 1.0)):.4g})"
                )
            )
        for env_name, st in (agent_doc.get("envs") or {}).items():
            if isinstance(st, dict):
                print(
                    (
                        f"{indent}agent env:{env_name}: {st['ref_passed']}/{st['total']} -> "
                        f"{st['quant_passed']}/{st['total']} (delta {float(st['delta']):+.1%}"
                        f", p={float(st['p_value']):.4g})"
                    )
                )


def _render_quantized_verdict(
    doc: dict[str, Any], raw_against: str, runtime: str, out_dir: str
) -> None:
    from actuator.cli._main import comparison_line, verdict_item

    print(f"  quantized verdict ({doc.get('runtime', runtime)}) against {raw_against}")
    files = doc.get("files") or ()
    for entry in files:
        item = verdict_item(doc, entry, include_document_verdicts=False)
        head = f"{item['file']} ({item.get('type') or doc.get('runtime', runtime)})"
        print("  " + ", ".join(part for part in (head, comparison_line(item)) if part))
        if len(files) > 1 and isinstance(entry, dict):
            _render_lc_and_agent(
                entry.get("long_context_recall"), entry.get("agent_verdict"), indent="    "
            )
    if len(files) <= 1:
        _render_lc_and_agent(doc.get("long_context_recall"), doc.get("agent_verdict"), indent="  ")
    print(f"  wrote {Path(out_dir) / 'quantized.json'}")


def _detect_run_dir(orig: Path, against_orig: Path) -> Path | None:
    for candidate in (orig, orig.parent, against_orig, against_orig.parent):
        if (candidate / "receipt.json").is_file():
            return candidate
    return None


def _judge_quantized(
    args: argparse.Namespace,
    *,
    run_kld: bool = True,
    long_context: bool = False,
    agent_eval: bool = False,
) -> int:
    from actuator.actuators import quantize
    from actuator.cli._main import EXIT_OK
    from actuator.eval.cli import _resolve_artifact
    from actuator.eval.quantized import judge_artifact
    from actuator.eval.quantized import resolve_agent_envs, resolve_long_context_lengths
    from actuator.recipes import compat

    _validate_quantized_args(args, long_context=long_context, agent_eval=agent_eval)
    json_mode = bool(getattr(args, "json", False))
    strict_gate = bool(getattr(args, "strict_gate", False))
    raw_artifact = str(args.artifact)
    raw_against = str(args.against)
    orig = Path(raw_artifact).expanduser()
    against_orig = Path(raw_against).expanduser()
    resolved_artifact = (
        _resolve_artifact(raw_artifact) if (orig / "receipt.json").is_file() else raw_artifact
    )
    resolved_against = _resolve_artifact(raw_against)

    runtime = str(getattr(args, "runtime", "auto") or "auto").strip().lower()
    kv_quant = getattr(args, "kv_quant", None)
    context = _opt_int(args, "context", 512)
    cpu_moe = getattr(args, "cpu_moe", None)
    cal_data = getattr(args, "calibration_data", None)
    eval_data = getattr(args, "data", None)
    lc_lengths = _parse_long_context_lengths(getattr(args, "long_context_lengths", None))
    agent_envs = _parse_agent_envs(getattr(args, "agent_envs", None))
    if long_context:
        lc_lengths = resolve_long_context_lengths(lc_lengths, max_context=context)
    if agent_eval:
        agent_envs = resolve_agent_envs(agent_envs)

    traits = compat.inspect_model_traits(resolved_artifact, allow_hub=True)
    report = compat.validate_block(
        "eval-quantized",
        traits,
        options={
            "runtime": runtime,
            "kv_quant": kv_quant,
            "context": context,
            "cpu_moe": cpu_moe,
            "data": eval_data,
        },
        calibration_data=cal_data,
        eval_data=eval_data,
    )
    report.raise_if_incompatible()
    for issue in report.issues:
        if issue.state == "degraded":
            print(f"  warning [{issue.block}]: {issue.message} ({issue.remedy})", file=sys.stderr)

    run_dir = _detect_run_dir(orig, against_orig)
    redirect = contextlib.redirect_stdout(sys.stderr) if json_mode else contextlib.nullcontext()
    merging = None
    with redirect:
        q_path = quantize.resolve_model_source(resolved_artifact, export_anyway=True)
        ref_path = quantize.resolve_model_source(resolved_against, export_anyway=True)
        try:
            if quantize.is_adapter(ref_path):
                import tempfile

                found = quantize.run_adapter(ref_path, export_anyway=True)
                beside = Path(args.out).expanduser().absolute().parent
                beside.mkdir(parents=True, exist_ok=True)
                merging = tempfile.TemporaryDirectory(
                    prefix=".actuator-full-", dir=beside, ignore_cleanup_errors=True
                )
                ref_path = quantize.merged(
                    found[0] if found else None, ref_path, Path(merging.name) / "merged"
                )
            doc = judge_artifact(
                q_path,
                reference_path=ref_path,
                out_dir=args.out,
                runtime=runtime,
                run_dir=run_dir,
                data_file=eval_data,
                calibration_file=cal_data,
                kv_quant=kv_quant,
                context=context,
                cpu_moe=cpu_moe,
                rollout_tokens=_opt_int(args, "rollout_tokens", 32),
                max_rollout_prompts=_opt_int(args, "max_rollout_prompts", 16),
                verbose=not json_mode,
                run_kld=run_kld,
                long_context=long_context,
                long_context_lengths=lc_lengths,
                needles_per_length=_opt_int(args, "needles_per_length", 3),
                agent_eval=agent_eval,
                agent_envs=agent_envs,
                max_agent_tasks=getattr(args, "max_agent_tasks", None),
                adapter_path=getattr(args, "adapter", None),
            )
        finally:
            if merging is not None:
                merging.cleanup()

    if json_mode:
        print(json.dumps(doc, indent=2, allow_nan=False))
    else:
        _render_quantized_verdict(doc, raw_against, runtime, str(args.out))
    if strict_gate:
        _enforce_quantized_strict_gate(
            doc, raw_artifact, long_context=long_context, agent_eval=agent_eval
        )
    return EXIT_OK
