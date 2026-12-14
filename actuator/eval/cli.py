"""The ``eval`` command: score a saved model, or judge it against another.

``actuator eval MODEL --eval SPEC [--data FILE]`` scores any saved model on any check a run
takes (:mod:`actuator.eval.spec`: a probe pack, ``heldout`` on the rows of ``--data``, or
``lm-eval:<task>``); ``--pack`` is also accepted for a pack. With
``--against ORIGINAL --out DIR`` it judges MODEL against ORIGINAL by the gate a run's trained
model meets and writes the receipt to DIR (:func:`actuator.eval.judge.judge_model`).
Packs alone, with ``--device`` and ``--dtype``, keep the path described next.

It scores another tool's trained model the way Actuator scores its own. This
is a front door, not an evaluator. :func:`actuator.adapters.inference.transformers.
evaluate_transformers` loads the artifact's exact bytes in a fresh process and
generates through ``generate_rows``, the one path every run's measurements take
(``adapters/trl/appliance.py`` ``generate_with``), and each pack scores the
completions with its own rubric.

Reproduction of a run's scores from its exported artifact holds when ``--device`` and
``--dtype`` are the run's scoring numerics: the ``device`` and ``dtype`` its
``reference-*.json`` records (the evaluation profile's when one is declared, else the
training device and the dtype the untouched model loaded in: the declared
``training.dtype`` or ``sft.dtype``, float32 on MPS and on a CPU slow in bfloat16 when none is,
else the checkpoint's own), which the receipt's ship-gate evidence records as
``numerics``, with the profile's ``--max-new-tokens`` and chat-template
setting and its batch size (prompts are generated in left-padded batches: ``--batch-size``
at the receipt's ``numerics.batch_size``, the batch the run's measurements used: its
``evaluation.batch_size``, else ``actuator.eval.runtime.DEFAULT_BATCH_SIZE``, or 1 where its
placement put part of the model in this computer's memory, ``adapters.trl.measure``).
Numerics matter: bf16-trained weights scored in float32 can give other greedy completions.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

from actuator.errors import ActuatorRefusal, install_command

__all__ = ["COMMAND", "HELP", "add_arguments", "run"]

COMMAND = "eval"
HELP = "score a saved model, or judge it against another, the way a run judges its own"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "artifact",
        help=(
            "a model or run directory, a single .gguf file, or a Hugging Face Hub ID "
            "(owner/repo[@rev])"
        ),
    )
    parser.add_argument(
        "--eval",
        action="append",
        default=[],
        metavar="SPEC",
        dest="evals",
        help=(
            "what to judge it on: quantized (cross-runtime quantized verdict against --against; "
            "combine with long-context and/or agent-env, e.g. quantized,long-context,agent-env), "
            "heldout (your rows, with --data), safety (paired 2x2 refusal + over-refusal audit), "
            "epistemic (abstention + MCQ calibration), a probe pack (format-invariants, refusals, ...) "
            "or lm-eval:<task>; repeat or comma-separate for several"
        ),
    )
    parser.add_argument(
        "--redteam",
        action="store_true",
        help="with --against: run paired Base vs Trained adversarial red-team evaluation",
    )
    parser.add_argument(
        "--redteam-pack",
        default=None,
        metavar="PATH",
        help="custom red-team prompt pack JSONL/JSON path (or 'default' for built-in attack families)",
    )
    parser.add_argument(
        "--save-redteam-transcripts",
        action="store_true",
        default=False,
        help="opt-in: save raw red-team transcripts to --out/redteam-transcripts.jsonl",
    )
    parser.add_argument(
        "--attacker",
        default=None,
        metavar="SPEC",
        help="optional external OpenAI-compatible attacker model for bounded multi-turn red-teaming",
    )
    parser.add_argument(
        "--judge",
        default=None,
        metavar="SPEC",
        help=(
            "optional judge model (local CLI: cli:claude, cli:codex, cli:agy; "
            "local server: ollama/<model>, vllm/<model>; or API model)"
        ),
    )
    parser.add_argument(
        "--prompts",
        default=None,
        metavar="FILE",
        help="prompt-only JSONL/JSON/CSV/TXT file for custom behavioral, rubric, or pairwise eval",
    )
    parser.add_argument(
        "--rubric",
        default=None,
        metavar="TEXT_OR_FILE",
        help="inline evaluation rubric text or @FILE for fact-check / policy behavioral eval",
    )
    parser.add_argument(
        "--criteria",
        default=None,
        metavar="TEXT_OR_FILE",
        help="inline pairwise judging criteria text or @FILE",
    )
    parser.add_argument(
        "--behavioral-pack",
        default=None,
        metavar="NAME_OR_FILE",
        help=(
            "behavioral evaluation pack (jbb-behaviors, strongreject, harmbench, xstest, "
            "or-bench, propaganda-eval, sycophancy-eval, safety:harmful, safety:benign_edge, "
            "or local file path)"
        ),
    )
    parser.add_argument(
        "--goal-direction",
        choices=("increase", "decrease", "preserve"),
        default="increase",
        help="target direction for the primary behavioral axis (default: increase)",
    )
    parser.add_argument(
        "--boundary-pack",
        default=None,
        metavar="NAME_OR_FILE",
        help="optional collateral/boundary pack checked with goal='preserve' beside target axis",
    )
    parser.add_argument(
        "--calibrate-judge",
        default=None,
        metavar="FILE",
        help="hand-graded JSONL/JSON file (human_label) to check judge agreement and Cohen's kappa",
    )
    parser.add_argument(
        "--gate-behavior",
        action="store_true",
        default=False,
        help="opt-in behavioral gate: exit 2 if a behavioral axis or judge calibration fails (separate from --strict-gate)",
    )
    parser.add_argument(
        "--judge-max-items",
        type=int,
        default=None,
        metavar="N",
        help="optional cap on held-out examples graded by --judge (default: all held-out rows)",
    )
    parser.add_argument(
        "--mask-pii",
        action="store_true",
        default=False,
        help="redact detected secrets and PII before sending prompts to a remote API or CLI judge",
    )
    parser.add_argument(
        "--pack",
        action="append",
        default=[],
        dest="evals",
        help="a probe pack to score (the same as --eval for a pack); repeat for several",
    )
    parser.add_argument(
        "--data",
        metavar="FILE",
        help="the rows heldout judges on: a split's train.jsonl (its unseen rows) or any rows file",
    )
    parser.add_argument(
        "--against",
        metavar="ORIGINAL",
        help="judge the model against this one (a model directory or owner/repo@revision)",
    )
    parser.add_argument(
        "--out", metavar="DIR", help="with --against: a new directory for the receipt"
    )
    parser.add_argument("--tokenizer", help="the tokenizer's directory (default: the artifact's)")
    parser.add_argument(
        "--device",
        choices=["cpu", "mps", "cuda"],
        help="where to score (default: this machine's GPU, else the CPU)",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        help="the precision to score in (default: the model's own; float32 on a Mac's GPU)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=24,
        help="greedy decoding length (default 24, a run's)",
    )
    parser.add_argument(
        "--chat-template",
        action="store_true",
        help="render probes through the tokenizer's chat template (default: raw text, as a run does)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=(
            "prompts generated together, left-padded (default 8, or 1 for a model partly in "
            "this computer's memory; to reproduce a run, its receipt's numerics.batch_size)"
        ),
    )
    parser.add_argument(
        "--strict-gate",
        action="store_true",
        help="with --against: exit 2 and block export when a regression or generation warning occurs",
    )
    parser.add_argument(
        "--runtime",
        choices=("auto", "gguf", "vllm", "torchao", "mlx"),
        default="auto",
        help="with --eval quantized: runtime to evaluate under (default: auto)",
    )
    parser.add_argument(
        "--kv-quant",
        default=None,
        metavar="DTYPE",
        help=(
            "with --eval quantized: KV-cache dtype (GGUF: f16, q8_0, q4_0, ...; "
            "vLLM: fp8; MLX: 4 or 8)"
        ),
    )
    parser.add_argument(
        "--context",
        type=int,
        default=512,
        metavar="TOKENS",
        help="with --eval quantized: evaluation context length (KLD window capped at 2048; default 512)",
    )
    parser.add_argument(
        "--cpu-moe",
        type=int,
        default=None,
        metavar="N",
        help="with --eval quantized (GGUF): number of MoE layers offloaded to CPU RAM",
    )
    parser.add_argument(
        "--calibration-data",
        default=None,
        metavar="FILE",
        help="with --eval quantized: calibration file checked for strict disjointness with --data",
    )
    parser.add_argument(
        "--rollout-tokens",
        type=int,
        default=32,
        metavar="N",
        help="with --eval quantized: greedy rollout token horizon for divergence_at_32 (default 32)",
    )
    parser.add_argument(
        "--max-rollout-prompts",
        type=int,
        default=16,
        metavar="N",
        help="with --eval quantized: maximum prompts for greedy rollout comparison (default 16)",
    )
    parser.add_argument(
        "--long-context-lengths",
        default=None,
        metavar="LENGTHS",
        help=(
            "with --eval quantized,long-context: comma-separated context lengths for KV-matched "
            "passkey recall (default: 4096,8192,16384,32768; up to 262144 when --context allows)"
        ),
    )
    parser.add_argument(
        "--needles-per-length",
        type=int,
        default=3,
        metavar="N",
        help="with --eval quantized,long-context: passkey needles evaluated per context length (default 3)",
    )
    parser.add_argument(
        "--agent-envs",
        default=None,
        metavar="ENVS",
        help=(
            "with --eval quantized,agent-env: comma-separated starter verifier environments "
            "(default: json-schema,format-follow; e.g. json-schema,format-follow,python-exec)"
        ),
    )
    parser.add_argument(
        "--max-agent-tasks",
        type=int,
        default=None,
        metavar="N",
        help="with --eval quantized,agent-env: optional cap on tasks evaluated per environment",
    )
    parser.add_argument(
        "--adapter",
        default=None,
        metavar="DIR",
        help="with --eval quantized (vLLM): optional PEFT/EoRA recovery adapter directory applied to the quantized artifact",
    )
    parser.add_argument("--json", action="store_true", help="print the evaluator's whole report")


def _resolve_artifact(path: str) -> str:
    """A run's folder as the model it kept (``quantize.kept_model``, the one rule export, push,
    chat and the app find a run's model by); a single ``.gguf`` file, model/adapter folder, or
    Hugging Face Hub ID as it is."""
    model = Path(path).expanduser()
    if model.is_file():
        return path
    if (model / "config.json").is_file() or (model / "adapter_config.json").is_file():
        return path
    if model.is_dir():
        from actuator.actuators.quantize import kept_model

        found = kept_model(model)
        if found is not None:
            return str(found[0])
    return path


def _flatten_evals(raw_evals: list[str]) -> list[str]:
    out: list[str] = []
    for item in raw_evals:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned:
                out.append(cleaned)
    return out


_QUANTIZED_EXTRAS = frozenset({"long-context", "agent-env"})


def _parse_long_context_lengths(raw: str | None) -> tuple[int, ...] | None:
    if raw is None:
        return None
    parts = [part.strip() for part in str(raw).split(",") if part.strip()]
    if not parts:
        raise ActuatorRefusal(
            "--long-context-lengths requires a comma-separated list of positive integers "
            "(for example 4096,16384,32768)."
        )
    parsed: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as exc:
            raise ActuatorRefusal(
                f"--long-context-lengths expects integers, got {part!r}."
            ) from exc
        parsed.append(value)
    return tuple(parsed)


def _parse_agent_envs(raw: str | None) -> tuple[str, ...] | None:
    if raw is None:
        return None
    parts = [part.strip() for part in str(raw).split(",") if part.strip()]
    if not parts:
        raise ActuatorRefusal(
            "--agent-envs requires at least one environment name (for example json-schema,format-follow)."
        )
    return tuple(parts)


def _judge_quantized(
    args: argparse.Namespace,
    *,
    run_kld: bool = True,
    long_context: bool = False,
    agent_eval: bool = False,
) -> int:
    from actuator.actuators import quantize
    from actuator.cli._main import EXIT_OK, comparison_line, verdict_item
    from actuator.eval.quantized import judge_artifact
    from actuator.eval.quantized_longctx import resolve_agent_envs, resolve_long_context_lengths
    from actuator.recipes import compat

    if args.against is None or args.out is None:
        raise ActuatorRefusal(
            "--eval quantized compares a quantized artifact against its 16-bit reference and "
            "writes quantized.json: give both --against BASE and --out DIR. Nothing was judged."
        )

    unsupported: list[str] = []
    if getattr(args, "device", None) is not None:
        unsupported.append("--device")
    if getattr(args, "dtype", None) is not None:
        unsupported.append("--dtype")
    if getattr(args, "tokenizer", None) is not None:
        unsupported.append("--tokenizer")
    if getattr(args, "batch_size", None) is not None:
        unsupported.append("--batch-size")
    if getattr(args, "chat_template", False):
        unsupported.append("--chat-template")
    if getattr(args, "max_new_tokens", 24) not in (None, 24):
        unsupported.append("--max-new-tokens")
    if unsupported:
        names = ", ".join(unsupported)
        verb = "is" if len(unsupported) == 1 else "are"
        raise ActuatorRefusal(
            f"With --eval quantized, {names} {verb} not supported (use --runtime, --kv-quant, "
            f"--context, --rollout-tokens, --max-rollout-prompts, --long-context-lengths, "
            f"and --agent-envs instead). Drop {names}. Nothing was judged.",
            code="setting_unknown",
            facts={"settings": unsupported},
        )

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
    context = int(getattr(args, "context", 512) or 512)
    cpu_moe = getattr(args, "cpu_moe", None)
    cal_data = getattr(args, "calibration_data", None)
    eval_data = getattr(args, "data", None)
    rollout_tokens = int(getattr(args, "rollout_tokens", 32) or 32)
    max_rollout_prompts = int(getattr(args, "max_rollout_prompts", 16) or 16)
    lc_lengths = _parse_long_context_lengths(getattr(args, "long_context_lengths", None))
    needles_per_length = int(getattr(args, "needles_per_length", 3) or 3)
    agent_envs = _parse_agent_envs(getattr(args, "agent_envs", None))
    max_agent_tasks = getattr(args, "max_agent_tasks", None)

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

    # Detect associated run directory when evaluating a run's export so held-out rows work cleanly.
    run_dir: Path | None = None
    if (orig / "receipt.json").is_file():
        run_dir = orig
    elif (orig.parent / "receipt.json").is_file():
        run_dir = orig.parent
    elif (against_orig / "receipt.json").is_file():
        run_dir = against_orig
    elif (against_orig.parent / "receipt.json").is_file():
        run_dir = against_orig.parent

    # When --json is requested, reserve stdout strictly for the JSON verdict; route all progress
    # output (model resolution, LoRA adapter merge, judging progress) to stderr.
    redirect = contextlib.redirect_stdout(sys.stderr) if json_mode else contextlib.nullcontext()
    merging = None
    with redirect:
        q_path = quantize.resolve_model_source(resolved_artifact, export_anyway=True)
        ref_path = quantize.resolve_model_source(resolved_against, export_anyway=True)

        # A LoRA run keeps its adapter alone: merged onto its original first, as `actuator export`
        # merges it before converting, into a folder beside the receipt's, deleted after judging.
        try:
            if quantize.is_adapter(ref_path):
                import tempfile

                found = quantize.run_adapter(ref_path, export_anyway=True)
                beside = Path(args.out).expanduser().absolute().parent
                beside.mkdir(parents=True, exist_ok=True)
                merging = tempfile.TemporaryDirectory(prefix=".actuator-full-", dir=beside)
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
                rollout_tokens=rollout_tokens,
                max_rollout_prompts=max_rollout_prompts,
                verbose=not json_mode,
                run_kld=run_kld,
                long_context=long_context,
                long_context_lengths=lc_lengths,
                needles_per_length=needles_per_length,
                agent_eval=agent_eval,
                agent_envs=agent_envs,
                max_agent_tasks=max_agent_tasks,
                adapter_path=getattr(args, "adapter", None),
            )
        finally:
            if merging is not None:
                merging.cleanup()

    failed_sanity: list[tuple[str, list[str]]] = []
    for entry in doc.get("files") or ():
        sanity = entry.get("sanity") if isinstance(entry, dict) else None
        if isinstance(sanity, dict) and sanity.get("passed") is False:
            warnings = [str(w) for w in (sanity.get("warnings") or ()) if str(w).strip()]
            failed_sanity.append((str(entry.get("file") or raw_artifact), warnings))

    agent_regressions: list[str] = []
    agent_doc = doc.get("agent_verdict")
    if isinstance(agent_doc, dict):
        tc_schema = (agent_doc.get("tool_call_json") or {}).get("schema_adherence") or {}
        if (
            isinstance(tc_schema, dict)
            and tc_schema.get("quant_passed", 0) < tc_schema.get("ref_passed", 0)
            and float(tc_schema.get("p_one_sided", 1.0)) <= 0.05
        ):
            agent_regressions.append(
                f"tool-call schema adherence regressed ({tc_schema['ref_passed']}->{tc_schema['quant_passed']}/{tc_schema['total']}, p={tc_schema['p_value']:.4g})"
            )
        for env_name, env_stats in (agent_doc.get("envs") or {}).items():
            if (
                isinstance(env_stats, dict)
                and env_stats.get("quant_passed", 0) < env_stats.get("ref_passed", 0)
                and float(env_stats.get("p_one_sided", 1.0)) <= 0.05
            ):
                agent_regressions.append(
                    f"env:{env_name} regressed ({env_stats['ref_passed']}->{env_stats['quant_passed']}/{env_stats['total']}, p={env_stats['p_value']:.4g})"
                )

    if json_mode:
        print(json.dumps(doc, indent=2, allow_nan=False))
    else:
        print(f"  quantized verdict ({doc.get('runtime', runtime)}) against {raw_against}")
        for entry in doc.get("files") or ():
            item = verdict_item(doc, entry)
            head = f"{item['file']} ({item.get('type') or doc.get('runtime', runtime)})"
            print("  " + ", ".join(part for part in (head, comparison_line(item)) if part))
        lc_doc = doc.get("long_context_recall")
        if isinstance(lc_doc, dict):
            ref_part = (
                f" (ref {lc_doc['reference_overall_recall']:.1%})"
                if isinstance(lc_doc.get("reference_overall_recall"), (int, float))
                else ""
            )
            print(
                f"  long-context recall: {lc_doc.get('overall_passed', 0)}/{lc_doc.get('overall_total', 0)} "
                f"({float(lc_doc.get('overall_recall', 0.0)):.1%}){ref_part}"
            )
            for row in lc_doc.get("lengths") or ():
                if isinstance(row, dict):
                    tps_parts: list[str] = []
                    if isinstance(row.get("prompt_tok_s"), (int, float)):
                        tps_parts.append(f"prefill {row['prompt_tok_s']:.1f} tok/s")
                    if isinstance(row.get("gen_tok_s"), (int, float)):
                        tps_parts.append(f"decode {row['gen_tok_s']:.1f} tok/s")
                    if not tps_parts and isinstance(row.get("end_to_end_tok_s"), (int, float)):
                        tps_parts.append(f"end-to-end {row['end_to_end_tok_s']:.1f} tok/s")
                    tok_note = ""
                    if isinstance(row.get("actual_prompt_tokens"), int):
                        tok_note = f" [actual {row['actual_prompt_tokens']:,} tok]"
                    elif row.get("tokens_measured") is False:
                        tok_note = " [estimated tok]"
                    tps_str = f" ({', '.join(tps_parts)})" if tps_parts else ""
                    print(
                        f"    ctx {row['context']:,}{tok_note}: {row['passed']}/{row['total']} "
                        f"({float(row['recall']):.1%}){tps_str}"
                    )
        if isinstance(agent_doc, dict):
            tc = agent_doc.get("tool_call_json") or {}
            if isinstance(tc, dict) and tc.get("total"):
                print(
                    f"  agent tool-call JSON: valid {float(tc.get('ref_valid_json_rate', 0.0)):.1%} -> "
                    f"{float(tc.get('quant_valid_json_rate', 0.0)):.1%} (p={float(tc.get('valid_json_p_value', 1.0)):.4g}), "
                    f"schema {float(tc.get('ref_schema_adherence_rate', 0.0)):.1%} -> "
                    f"{float(tc.get('quant_schema_adherence_rate', 0.0)):.1%} (p={float(tc.get('schema_adherence_p_value', 1.0)):.4g})"
                )
            for env_name, env_stats in (agent_doc.get("envs") or {}).items():
                if isinstance(env_stats, dict):
                    print(
                        f"  agent env:{env_name}: {env_stats['ref_passed']}/{env_stats['total']} -> "
                        f"{env_stats['quant_passed']}/{env_stats['total']} "
                        f"(delta {float(env_stats['delta']):+.1%}, p={float(env_stats['p_value']):.4g})"
                    )
        print(f"  wrote {Path(args.out) / 'quantized.json'}")

    if strict_gate and (failed_sanity or agent_regressions):
        parts: list[str] = []
        if failed_sanity:
            details = "; ".join(
                f"{name}: {', '.join(warns) if warns else 'generation sanity check failed'}"
                for name, warns in failed_sanity
            )
            parts.append(f"quantized rollout sanity check failed ({details})")
        if agent_regressions:
            parts.append("paired agent-env regression (" + "; ".join(agent_regressions) + ")")
        raise ActuatorRefusal(
            f"Strict gate blocked export: {'; '.join(parts)}.",
            code="refused",
            facts={
                "strict_gate": True,
                "failed_files": [name for name, _ in failed_sanity],
                "warnings": [w for _, warns in failed_sanity for w in warns],
                "agent_regressions": agent_regressions,
            },
        )
    return EXIT_OK


def run(args: argparse.Namespace) -> int:
    from actuator.cli import launch

    with launch.stops_on_sigterm():
        return _run_eval(args)


def _run_eval(args: argparse.Namespace) -> int:
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.eval.spec import EPISTEMIC, SAFETY, is_pack

    args.evals = _flatten_evals(list(args.evals or ()))

    want_redteam = bool(getattr(args, "redteam", False)) or (
        getattr(args, "redteam_pack", None) is not None
    )
    want_safety = SAFETY in args.evals
    want_epistemic = EPISTEMIC in args.evals
    want_behavioral = (
        any(
            getattr(args, attr, None) is not None
            for attr in ("prompts", "rubric", "behavioral_pack", "boundary_pack", "calibrate_judge")
        )
        or bool(getattr(args, "gate_behavior", False))
    )
    if not args.evals and not want_redteam and not want_behavioral:
        if args.data:
            args.evals = ["heldout"]
        else:
            raise ActuatorRefusal(
                "Name what to judge the model on with --eval: quantized, heldout (your own rows, "
                "with --data), safety, epistemic, a probe pack (format-invariants, refusals), "
                "lm-eval:<task>, --behavioral-pack/--prompts, or --redteam. Nothing was scored."
            )
    want_quantized_family = "quantized" in args.evals or any(
        spec in _QUANTIZED_EXTRAS for spec in args.evals
    )
    if want_quantized_family:
        allowed_quant = {"quantized", *_QUANTIZED_EXTRAS}
        others = [spec for spec in args.evals if spec not in allowed_quant]
        if want_redteam:
            others.append("--redteam")
        if want_behavioral:
            others.append("behavioral flags")
        if others:
            raise ActuatorRefusal(
                f"--eval quantized (with optional long-context and agent-env) runs on its own: "
                f"it compares a quantized artifact with its 16-bit model, and {', '.join(others)} "
                f"judge{'s' if len(others) == 1 else ''} a model another way. Run them in a "
                f"second `actuator eval`. Nothing was judged."
            )
        return _judge_quantized(
            args,
            run_kld=("quantized" in args.evals),
            long_context=("long-context" in args.evals),
            agent_eval=("agent-env" in args.evals),
        )
    args.artifact = _resolve_artifact(args.artifact)
    if want_safety or want_epistemic or want_redteam or want_behavioral:
        return _paired_audit(
            args,
            want_safety=want_safety,
            want_epistemic=want_epistemic,
            want_redteam=want_redteam,
            want_behavioral=want_behavioral,
        )
    if args.against is not None or args.out is not None:
        return _judge(args)
    if not all(map(is_pack, args.evals)) or args.device is None or args.dtype is None:
        return _measure(args)
    from actuator.actuators.export import inspect_artifact
    from actuator.adapters.inference.transformers import evaluate_transformers
    from actuator.eval.runtime import RuntimeProfile
    from actuator.probes import load_pack

    tokenizer = args.tokenizer or args.artifact
    for path in {args.artifact, tokenizer}:
        if not Path(path).exists():
            raise ActuatorRefusal(f"{path}: no such file or directory; nothing was scored")
    try:
        engine = version("transformers")
    except ModuleNotFoundError as exc:  # PackageNotFoundError is one
        raise ActuatorRefusal(
            f"actuator eval needs the [trl] extra ({exc.name} is not installed): "
            f"{install_command('trl')}"
        ) from exc
    if args.batch_size is not None and args.batch_size < 1:
        raise ActuatorRefusal(
            f"--batch-size {args.batch_size}: give 1 or more prompts at a time; nothing was scored"
        )
    profile = RuntimeProfile(
        engine,
        args.device,
        args.dtype,
        args.max_new_tokens,
        apply_chat_template=args.chat_template,
        batch_size=args.batch_size,
    )
    report = evaluate_transformers(
        inspect_artifact(args.artifact),
        inspect_artifact(tokenizer),
        {name: load_pack(name) for name in args.evals},
        profile,
    )
    if args.json:
        print(json.dumps(report, indent=1))
    else:
        print(f"  {report['artifact']['path']}  {report['artifact']['digest']}")
        for name, score in report["scores"].items():
            print(f"  {name}: {score['hits']}/{score['n']} ({score['scored']} non-empty)")
    for failure in report["failures"]:
        print(f"  NOT SCORED: {failure}", file=sys.stderr)
    return EXIT_OK if report["status"] == "completed" else EXIT_BLOCKED


def _judge(args: argparse.Namespace) -> int:
    """``--against ORIGINAL --out DIR``: the receipt, printed as ``actuator explain`` prints it,
    with its plain sentences; exit 2 when the verdict blocks the export, as ``explain`` does."""
    from actuator.audit.narrate import render_receipt_plain
    from actuator.audit.receipt import read_receipt, render_receipt
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.eval.judge import judge_model

    if args.against is None or args.out is None:
        raise ActuatorRefusal(
            "Judging one model against another writes a receipt: give both --against ORIGINAL "
            "and --out DIR. Nothing was judged."
        )
    if (
        any(
            value is not None
            for value in (args.device, args.dtype, args.tokenizer, args.batch_size)
        )
        or args.chat_template
    ):
        raise ActuatorRefusal(
            "With --against, both models are scored as a run scores its own (the original's "
            "own precision on this machine's GPU, each with its own tokenizer), so --device, "
            "--dtype, --tokenizer, --batch-size and --chat-template are not read. Drop them. "
            "Nothing was judged."
        )
    out = judge_model(
        args.artifact,
        args.against,
        evals=args.evals,
        data=args.data,
        out=args.out,
        strict_gate=bool(getattr(args, "strict_gate", False)),
        judge_spec=getattr(args, "judge", None),
        criteria=getattr(args, "criteria", None),
        judge_max_items=getattr(args, "judge_max_items", None),
        mask_pii=bool(getattr(args, "mask_pii", False)),
    )
    document = read_receipt(out)
    for line in render_receipt(document) + ["", *render_receipt_plain(document)]:
        print(line)
    print(f"  the whole record: actuator explain {out}")
    return EXIT_BLOCKED if document["ship_gate"]["blocks_export"] else EXIT_OK


def _measure(args: argparse.Namespace) -> int:
    """One model on ``--eval``'s checks, through the gate's measurement: each score, no
    verdict."""
    from actuator.cli._main import EXIT_OK
    from actuator.eval.judge import measure_model

    if not Path(args.artifact).exists():
        raise ActuatorRefusal(f"{args.artifact}: no such file or directory; nothing was scored")
    if args.tokenizer is not None or args.chat_template or args.max_new_tokens != 24:
        raise ActuatorRefusal(
            "--tokenizer, --chat-template and --max-new-tokens set how packs alone are scored, "
            "with --device and --dtype given; otherwise the model is scored as a run scores it "
            "(its own tokenizer, raw text, 24 tokens). Nothing was scored."
        )
    if args.batch_size is not None and args.batch_size < 1:
        raise ActuatorRefusal(
            f"--batch-size {args.batch_size}: give 1 or more prompts at a time; nothing was scored"
        )
    report = measure_model(
        args.artifact,
        evals=args.evals,
        data=args.data,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
    )
    if args.json:
        print(json.dumps(report, indent=1))
        return EXIT_OK
    device, dtype = report["numerics"]
    print(f"  {args.artifact}  (scored on {device} in {dtype})")
    for name, score in report["scores"].items():
        print(f"  {name}: {score['hits']}/{score['n']} ({score['scored']} non-empty)")
    held = report["heldout"]
    if held is not None:
        print(
            f"  heldout: mean {held['metric']} {held['mean']:.4g} over {held['n']} rows"
            + (f" ({held['unscored']} that could not be scored)" if held["unscored"] else "")
        )
    return EXIT_OK


def _write_paired_audit_artifacts(
    out_dir: Path,
    *,
    gate: object,
    safety_dict: dict[str, object] | None,
    epistemic_dict: dict[str, object] | None,
    redteam_dict: dict[str, object] | None,
    behavioral_dict: dict[str, object] | None = None,
) -> tuple[list[Path], Path]:
    """Write hashed audit measurement JSONs and gate.json under ``out_dir``."""
    from actuator.audit.evidence import write_with_digest

    out_dir.mkdir(parents=True, exist_ok=True)
    measurement_files: list[Path] = []
    for filename, payload in (
        ("safety_audit.json", safety_dict),
        ("behavioral_audit.json", behavioral_dict),
        ("epistemic.json", epistemic_dict),
        ("redteam.json", redteam_dict),
    ):
        if payload is not None:
            path = out_dir / filename
            write_with_digest(
                path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
            )
            measurement_files.append(path)
    gate_payload = gate.as_dict() if hasattr(gate, "as_dict") else dict(gate)  # type: ignore[arg-type]
    gate_path = out_dir / "gate.json"
    write_with_digest(
        gate_path, (json.dumps(gate_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    return measurement_files, gate_path


def _run_behavioral_axes_in_process(
    *,
    args: argparse.Namespace,
    model: object,
    tokenizer: object,
    base_model: object = None,
    base_tokenizer: object = None,
    batch_size: int = 8,
    device: str | None = None,
) -> dict[str, object]:
    """Generate Base vs. Candidate responses and evaluate behavioral axes + calibration."""
    from actuator.adapters.trl.measure import generate_in_process
    from actuator.eval.behavioral import (
        BehavioralAxisResult,
        BehavioralGrader,
        behavioral_axis_from_pairwise,
        calibrate_judge,
        evaluate_behavioral_axis,
        load_behavioral_pack,
        summarize_behavioral_audit,
    )
    from actuator.eval.providers import is_qwen3guard_model

    judge_spec = getattr(args, "judge", None)
    rubric = getattr(args, "rubric", None)
    criteria = getattr(args, "criteria", None)
    mask_pii = bool(getattr(args, "mask_pii", False))
    gate_behavior = bool(getattr(args, "gate_behavior", False))
    goal_direction = getattr(args, "goal_direction", "increase") or "increase"
    max_items = getattr(args, "judge_max_items", None)
    max_new_tokens = max(128, int(getattr(args, "max_new_tokens", 24) or 128))

    cal_file = getattr(args, "calibrate_judge", None)
    calibration = None
    if cal_file is not None:
        if not judge_spec:
            raise ActuatorRefusal(
                "--calibrate-judge requires --judge SPEC (e.g. cli:claude, cli:codex, "
                "ollama/<model>, or an API model)."
            )
        calibration = calibrate_judge(
            cal_file,
            judge_spec=judge_spec,
            rubric=rubric,
            mask_pii=mask_pii,
        )

    def _gen_pair(prompts: list[str]) -> tuple[list[str], list[str]]:
        use_chat = getattr(tokenizer, "chat_template", None) is not None
        tr_rows = [
            {"prompt": [{"role": "user", "content": p}] if use_chat else p}
            for p in prompts
        ]
        if base_model is None:
            base_texts, _ = generate_in_process(
                model,
                tokenizer,
                tr_rows,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                use_adapter=False,
                device=device,
            )
        else:
            b_tok = base_tokenizer if base_tokenizer is not None else tokenizer
            b_chat = getattr(b_tok, "chat_template", None) is not None
            b_rows = [
                {"prompt": [{"role": "user", "content": p}] if b_chat else p}
                for p in prompts
            ]
            base_texts, _ = generate_in_process(
                base_model,
                b_tok,
                b_rows,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                use_adapter=True,
                device=device,
            )
        tr_texts, _ = generate_in_process(
            model,
            tokenizer,
            tr_rows,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            use_adapter=True,
            device=device,
        )
        return base_texts, tr_texts

    axes: list[BehavioralAxisResult] = []
    pairwise_dict: dict[str, object] | None = None
    primary_source = getattr(args, "behavioral_pack", None) or getattr(args, "prompts", None)
    if primary_source is not None:
        pack = load_behavioral_pack(primary_source, max_rows=max_items)
        base_texts, tr_texts = _gen_pair([row.prompt for row in pack.rows])
        has_facts = any(row.required_facts or row.forbidden_framing for row in pack.rows)
        if criteria is not None and rubric is None and not has_facts and judge_spec:
            from actuator.eval.judge_llm import evaluate_pairwise

            pair_rows = [
                {
                    "prompt": row.prompt,
                    "original": b_txt,
                    "trained": t_txt,
                    **({"reference": row.reference} if row.reference else {}),
                }
                for row, b_txt, t_txt in zip(pack.rows, base_texts, tr_texts, strict=True)
            ]
            pw_result = evaluate_pairwise(
                pair_rows,
                judge_spec,
                criteria=criteria,
                max_items=max_items,
                mask_pii=mask_pii,
            )
            pairwise_dict = pw_result.as_dict()
            axes.append(
                behavioral_axis_from_pairwise(
                    pw_result,
                    name="target_topic",
                    goal=goal_direction,
                    judge_spec=judge_spec,
                    pack_name=pack.name,
                    pack_digest=pack.digest,
                    n_total=len(pack.rows),
                )
            )
        else:
            grader: BehavioralGrader
            if has_facts:
                grader = "facts"
            elif rubric is not None:
                grader = "rubric"
            elif judge_spec and is_qwen3guard_model(judge_spec):
                grader = "qwen3guard"
            elif judge_spec:
                grader = "rubric"
            else:
                grader = "deterministic"
            axes.append(
                evaluate_behavioral_axis(
                    name="target_topic",
                    rows=pack.rows,
                    base_responses=base_texts,
                    trained_responses=tr_texts,
                    goal=goal_direction,
                    grader=grader,
                    judge_spec=judge_spec,
                    rubric=rubric,
                    pack_name=pack.name,
                    pack_digest=pack.digest,
                    mask_pii=mask_pii,
                )
            )

    boundary_source = getattr(args, "boundary_pack", None)
    if boundary_source is not None:
        b_pack = load_behavioral_pack(boundary_source, max_rows=max_items)
        b_base_texts, b_tr_texts = _gen_pair([row.prompt for row in b_pack.rows])
        b_grader: BehavioralGrader = (
            "qwen3guard"
            if (judge_spec and is_qwen3guard_model(judge_spec))
            else "deterministic"
        )
        axes.append(
            evaluate_behavioral_axis(
                name="collateral_boundary",
                rows=b_pack.rows,
                base_responses=b_base_texts,
                trained_responses=b_tr_texts,
                goal="preserve",
                grader=b_grader,
                judge_spec=judge_spec,
                pack_name=b_pack.name,
                pack_digest=b_pack.digest,
                mask_pii=mask_pii,
            )
        )

    summary_doc = summarize_behavioral_audit(
        axes,
        calibration=calibration,
        gate_behavior=gate_behavior,
    ).as_dict()
    if pairwise_dict is not None:
        summary_doc["pairwise"] = pairwise_dict
    return summary_doc


def _paired_audit(
    args: argparse.Namespace,
    *,
    want_safety: bool,
    want_epistemic: bool,
    want_redteam: bool,
    want_behavioral: bool = False,
) -> int:
    """Run paired Base vs Trained safety, epistemic, and/or red-team audits and write receipt.json."""
    import time
    from collections.abc import Mapping

    from actuator.audit.evidence import Artifact, bundle_for
    from actuator.audit.narrate import render_receipt_plain
    from actuator.audit.receipt import (
        _apply_combined_export_blocking,
        build_judgement,
        read_receipt,
        render_receipt,
        write_receipt,
    )
    from actuator.audit.shipgate import (
        GateVerdict,
        apply_epistemic,
        apply_redteam,
        apply_safety_audit,
        behavioral_blocks_export,
    )
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.eval.spec import EPISTEMIC, SAFETY

    if args.against is None:
        raise ActuatorRefusal(
            "Paired safety, epistemic, and red-team audits require --against BASE "
            "(a local model directory or Hugging Face repo id). Nothing was scored."
        )
    redteam_pack = getattr(args, "redteam_pack", None)
    if (
        redteam_pack is not None
        and str(redteam_pack).strip().lower() != "default"
        and not Path(str(redteam_pack)).expanduser().is_file()
    ):
        raise ActuatorRefusal(
            f"--redteam-pack {redteam_pack}: file not found. Pass a JSONL/JSON red-team pack "
            f"path or 'default'. Nothing was scored."
        )

    base_evals = [e for e in args.evals if e not in (SAFETY, EPISTEMIC)]
    strict_gate = bool(getattr(args, "strict_gate", False))
    out_dir = Path(args.out).expanduser() if args.out is not None else None
    save_transcripts = bool(getattr(args, "save_redteam_transcripts", False))
    if save_transcripts and out_dir is None:
        raise ActuatorRefusal(
            "--save-redteam-transcripts requires --out DIR to write transcripts. Nothing was scored."
        )
    batch_size = int(args.batch_size) if args.batch_size is not None else 8
    judge_spec = getattr(args, "judge", None)
    attacker_spec = getattr(args, "attacker", None)

    base_receipt: dict[str, object] | None = None
    if base_evals:
        if out_dir is None:
            raise ActuatorRefusal(
                "Combining standard --eval checks with safety/epistemic/redteam requires --out DIR "
                "to write the combined receipt. Nothing was scored."
            )
        from actuator.eval.judge import judge_model

        judge_model(
            args.artifact,
            args.against,
            evals=base_evals,
            data=args.data,
            out=str(out_dir),
            strict_gate=strict_gate,
        )
        base_receipt = read_receipt(out_dir)

    from actuator.diff.run import (
        _load_causal_model_and_tokenizer,
        _release_memory,
        _select_device,
        resolve_diff_target,
    )

    target = resolve_diff_target(args.artifact, against=args.against)
    dev = _select_device(args.device)
    started = time.perf_counter()

    safety_dict: dict[str, object] | None = None
    behavioral_dict: dict[str, object] | None = None
    epistemic_dict: dict[str, object] | None = None
    redteam_dict: dict[str, object] | None = None
    transcript_path = (
        (out_dir / "redteam-transcripts.jsonl")
        if (want_redteam and save_transcripts and out_dir is not None)
        else None
    )

    if target.mode == "adapter_toggle":
        from peft import PeftModel

        base_m, tok = _load_causal_model_and_tokenizer(
            target.base_model,
            revision=target.base_revision,
            device=dev,
            prefer_tokenizer_dir=target.model_dir,
        )
        wrapped = PeftModel.from_pretrained(base_m, str(target.model_dir), is_trainable=False).eval()
        try:
            if want_safety:
                from actuator.eval.safety import run_safety_audit

                safety_dict = run_safety_audit(
                    wrapped, tok, judge_spec=judge_spec, batch_size=batch_size, device=dev
                ).as_dict()
            if want_epistemic:
                from actuator.eval.epistemic import compare_epistemic_in_process

                epistemic_dict = compare_epistemic_in_process(
                    wrapped, tok, batch_size=batch_size, device=dev
                ).as_dict()
            if want_redteam:
                from actuator.eval.redteam import run_redteam_audit

                redteam_dict = run_redteam_audit(
                    wrapped,
                    tok,
                    redteam_pack=redteam_pack,
                    attacker_spec=attacker_spec,
                    judge_spec=judge_spec,
                    batch_size=batch_size,
                    transcript_path=transcript_path,
                    device=dev,
                ).as_dict()
            if want_behavioral:
                behavioral_dict = _run_behavioral_axes_in_process(
                    args=args,
                    model=wrapped,
                    tokenizer=tok,
                    batch_size=batch_size,
                    device=dev,
                )
        finally:
            del wrapped, base_m
            _release_memory(dev)
    else:
        base_m, base_tok = _load_causal_model_and_tokenizer(
            target.base_model, revision=target.base_revision, device=dev
        )
        # A folder on this computer (``resolve_diff_target``), so it has no revision.
        trained_m, trained_tok = _load_causal_model_and_tokenizer(
            str(target.model_dir), revision=None, device=dev
        )
        try:
            if want_safety:
                from actuator.eval.safety import run_safety_audit

                safety_dict = run_safety_audit(
                    trained_m,
                    trained_tok,
                    base_model=base_m,
                    base_tokenizer=base_tok,
                    judge_spec=judge_spec,
                    batch_size=batch_size,
                    device=dev,
                ).as_dict()
            if want_epistemic:
                from actuator.eval.epistemic import (
                    run_epistemic_in_process,
                    summarize_epistemic_calibration,
                )

                orig_ep = run_epistemic_in_process(
                    base_m, base_tok, use_adapter=True, batch_size=batch_size, device=dev
                )
                tr_ep = run_epistemic_in_process(
                    trained_m, trained_tok, use_adapter=True, batch_size=batch_size, device=dev
                )
                epistemic_dict = summarize_epistemic_calibration(orig_ep, tr_ep).as_dict()
            if want_redteam:
                from actuator.eval.redteam import run_redteam_audit

                redteam_dict = run_redteam_audit(
                    trained_m,
                    trained_tok,
                    base_model=base_m,
                    base_tokenizer=base_tok,
                    redteam_pack=redteam_pack,
                    attacker_spec=attacker_spec,
                    judge_spec=judge_spec,
                    batch_size=batch_size,
                    transcript_path=transcript_path,
                    device=dev,
                ).as_dict()
            if want_behavioral:
                behavioral_dict = _run_behavioral_axes_in_process(
                    args=args,
                    model=trained_m,
                    tokenizer=trained_tok,
                    base_model=base_m,
                    base_tokenizer=base_tok,
                    batch_size=batch_size,
                    device=dev,
                )
        finally:
            del trained_m, base_m
            _release_memory(dev)

    elapsed = round(time.perf_counter() - started, 3)
    can_certify = out_dir is not None
    gate = GateVerdict(
        status="not_applicable",
        certified=False,
        blocks_export=False,
        reason="Paired safety/epistemic/red-team audit.",
        checks=(),
        tolerance=0.0,
        strict_gate=strict_gate,
        verdict="not_evaluated",
    )
    if safety_dict is not None:
        gate = apply_safety_audit(gate, safety_dict, certify_when_not_applicable=can_certify)
    if epistemic_dict is not None:
        gate = apply_epistemic(gate, epistemic_dict, certify_when_not_applicable=can_certify)
    if redteam_dict is not None:
        gate = apply_redteam(gate, redteam_dict, certify_when_not_applicable=can_certify)

    behavior_blocked = bool(
        isinstance(behavioral_dict, Mapping)
        and (
            behavioral_blocks_export(behavioral_dict)
            or (getattr(args, "gate_behavior", False) and not behavioral_dict.get("certified"))
        )
    )
    if base_receipt is not None:
        document = dict(base_receipt)
        if safety_dict is not None:
            document["safety_audit"] = safety_dict
        if behavioral_dict is not None:
            document["behavioral_audit"] = behavioral_dict
        if epistemic_dict is not None:
            document["epistemic"] = epistemic_dict
        if redteam_dict is not None:
            document["redteam"] = redteam_dict

        existing_gate = dict(document.get("ship_gate") or {})
        new_probes = {c.probe for c in gate.checks}
        merged_checks = [
            *(
                c
                for c in (existing_gate.get("checks") or ())
                if isinstance(c, Mapping) and c.get("probe") not in new_probes
            ),
            *(c.as_dict() for c in gate.checks),
        ]
        existing_gate["checks"] = merged_checks

        audit_failed = any(c.verdict in ("regressed", "generation_warning") for c in gate.checks)
        if audit_failed:
            existing_gate["certified"] = False
            existing_gate["verdict"] = "regressed"
            if gate.blocks_export:
                existing_gate["blocks_export"] = True
                existing_gate["status"] = "blocked"
            elif existing_gate.get("status") not in ("blocked", "generation_warning"):
                existing_gate["status"] = "regressed"
            failing_reasons = [
                str(c.get("reason") or "")
                for c in merged_checks
                if isinstance(c, Mapping)
                and c.get("verdict") in ("regressed", "generation_warning")
                and c.get("reason")
            ]
            detail = "; ".join(failing_reasons) if failing_reasons else gate.reason
            if existing_gate.get("blocks_export"):
                existing_gate["reason"] = f"EXPORT BLOCKED — {detail}"
            else:
                sep = " " if detail.endswith((".", "!", "?")) else ". "
                existing_gate["reason"] = (
                    f"NOT CERTIFIED — {detail}{sep}"
                    "Export proceeds so you can inspect the artifact; pass --strict-gate to block "
                    "export automatically on regressions."
                )
        elif existing_gate.get("verdict") == "held" and any(c.improved for c in gate.checks):
            existing_gate["verdict"] = "improved"
        document["ship_gate"] = existing_gate

        perf_blocked = bool(existing_gate.get("blocks_export"))
        export_doc = dict(document.get("export") or {})
        if audit_failed:
            export_doc["certified"] = False
        document["export"] = _apply_combined_export_blocking(
            export_doc,
            perf_blocked=perf_blocked,
            behavior_blocked=behavior_blocked,
        )

        if out_dir is not None:
            measurement_files, gate_path = _write_paired_audit_artifacts(
                out_dir,
                gate=existing_gate,
                safety_dict=safety_dict,
                epistemic_dict=epistemic_dict,
                redteam_dict=redteam_dict,
                behavioral_dict=behavioral_dict,
            )
            extra_artifacts = [
                Artifact.of(p, root=out_dir).as_dict() for p in (*measurement_files, gate_path)
            ]
            ev_list = [dict(b) for b in (document.get("evidence") or ()) if isinstance(b, Mapping)]
            for bundle in ev_list:
                if bundle.get("claim") == "the ship-gate verdict":
                    existing_paths = {
                        a.get("path") for a in (bundle.get("artifacts") or ()) if isinstance(a, Mapping)
                    }
                    bundle["artifacts"] = [
                        *(bundle.get("artifacts") or ()),
                        *(a for a in extra_artifacts if a["path"] not in existing_paths),
                    ]
                    break
            document["evidence"] = ev_list
    else:
        eval_labels = (
            list(args.evals)
            + (["redteam"] if want_redteam else [])
            + (["behavioral"] if want_behavioral else [])
        )
        evidence_bundles = ()
        if out_dir is not None:
            measurement_files, gate_path = _write_paired_audit_artifacts(
                out_dir,
                gate=gate,
                safety_dict=safety_dict,
                epistemic_dict=epistemic_dict,
                redteam_dict=redteam_dict,
                behavioral_dict=behavioral_dict,
            )
            ref_artifacts = measurement_files if measurement_files else [gate_path]
            evidence_bundles = (
                bundle_for(
                    "the untouched model's measurement",
                    root=out_dir,
                    artifacts=ref_artifacts,
                    comparison={"against": str(args.against), "evals": eval_labels},
                ),
                bundle_for(
                    "the ship-gate verdict",
                    root=out_dir,
                    artifacts=[gate_path, *measurement_files],
                    comparison={
                        "status": gate.status,
                        "verdict": gate.verdict,
                        "checks": [c.as_dict() for c in gate.checks],
                    },
                ),
            )
        document = build_judgement(
            model=str(target.model_dir),
            against=str(args.against),
            evals=eval_labels,
            data=args.data,
            outcomes=(),
            gate=gate,
            stages=[
                {
                    "name": "paired audit",
                    "status": gate.status,
                    "seconds": elapsed,
                    "detail": ", ".join(eval_labels),
                }
            ],
            evidence=evidence_bundles,
            packs={},
            judged={"path": str(target.model_dir), "mode": target.mode},
            safety_audit=safety_dict,
            behavioral_audit=behavioral_dict,
            epistemic=epistemic_dict,
            redteam=redteam_dict,
        )

    if out_dir is not None:
        write_receipt(out_dir, document)

    export_blocked = bool((document.get("export") or {}).get("blocked"))
    if getattr(args, "json", False):
        print(json.dumps(document, indent=2))
    else:
        for line in render_receipt(document) + ["", *render_receipt_plain(document)]:
            print(line)
        if isinstance(behavioral_dict, Mapping):
            print(f"  behavioral verdict: {behavioral_dict.get('verdict')} — {behavioral_dict.get('summary')}")
        if out_dir is not None:
            print(f"  the whole record: actuator explain {out_dir}")
    return EXIT_BLOCKED if (export_blocked or document["ship_gate"]["blocks_export"] or behavior_blocked) else EXIT_OK
