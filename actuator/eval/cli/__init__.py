"""The ``actuator eval`` CLI front door: score a saved model or judge it against another."""

from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

from actuator.errors import ActuatorRefusal, install_command

__all__ = ["COMMAND", "HELP", "add_arguments", "judge_in_harness", "regrade", "run"]

COMMAND = "eval"
HELP = "score a saved model, or judge it against another, the way a run judges its own"


def _resolve_artifact(path: str) -> str:
    """Resolve a run folder to its kept model/adapter; return files, model dirs, or Hub IDs as-is."""
    model = Path(path).expanduser()
    if (
        model.is_file()
        or (model / "config.json").is_file()
        or (model / "adapter_config.json").is_file()
    ):
        return path
    if model.is_dir():
        from actuator.actuators.quantize import kept_model

        found = kept_model(model)
        if found is not None:
            return str(found[0])
    return path


def _flatten_evals(raw_evals: list[str]) -> list[str]:
    return [
        cleaned for item in raw_evals for part in str(item).split(",") if (cleaned := part.strip())
    ]


from actuator.eval.cli._args import add_arguments
from actuator.eval.cli._harness import _eval_harness, judge_in_harness
from actuator.eval.cli._paired import _paired_audit
from actuator.eval.cli._quantized import (
    _QUANTIZED_EXTRAS,
    _active_quantized_flags,
    _judge_quantized,
)


def regrade(args: argparse.Namespace) -> int:
    """``--regrade``: rescore saved held-out answers in ``args.artifact`` with no model loaded."""
    from actuator.cli._main import EXIT_OK
    from actuator.eval.regrade import regrade_run, render_regrade_report

    raw_kv = getattr(args, "kv_cache", None)
    if raw_kv is not None:
        from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

        args.kv_cache = normalize_kv_cache_mode(raw_kv)

    given = [
        flag
        for flag, value in (
            ("--eval/--pack", getattr(args, "evals", None)),
            ("--data", getattr(args, "data", None)),
            ("--against", getattr(args, "against", None)),
            ("--out", getattr(args, "out", None)),
            ("--tokenizer", getattr(args, "tokenizer", None)),
            ("--device", getattr(args, "device", None)),
            ("--dtype", getattr(args, "dtype", None)),
            ("--batch-size", getattr(args, "batch_size", None) is not None),
            ("--chat-template", getattr(args, "chat_template", False)),
            ("--strict-gate", getattr(args, "strict_gate", False)),
            ("--max-new-tokens", getattr(args, "max_new_tokens", 24) != 24),
            ("--kv-cache", getattr(args, "kv_cache", None) is not None),
        )
        if value
    ] + _active_quantized_flags(args)
    if given:
        raise ActuatorRefusal(
            f"--regrade scores the answers the run saved, with no model loaded, so "
            f"{', '.join(given)} {'is' if len(given) == 1 else 'are'} not read. Drop "
            f"{'it' if len(given) == 1 else 'them'}. Nothing was scored."
        )
    report = regrade_run(
        args.artifact,
        verifier=getattr(args, "verifier", None),
        group_col=getattr(args, "group_col", None) or "eval_name",
    )
    if getattr(args, "json", False):
        print(json.dumps(report, indent=1, ensure_ascii=False))
    else:
        for line in render_regrade_report(report):
            print(line)
    return EXIT_OK


def run(args: argparse.Namespace) -> int:
    from actuator.cli import launch

    with launch.stops_on_sigterm():
        return _run_eval(args)


def _eval_packs_transformers(args: argparse.Namespace) -> int:
    from actuator.actuators.export import inspect_artifact
    from actuator.adapters.inference.transformers import evaluate_transformers
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.eval.runtime import RuntimeProfile
    from actuator.probes import load_pack

    tokenizer = args.tokenizer or args.artifact
    for path in {args.artifact, tokenizer}:
        if not Path(path).exists():
            raise ActuatorRefusal(f"{path}: no such file or directory; nothing was scored")
    try:
        engine = version("transformers")
    except ModuleNotFoundError as exc:
        raise ActuatorRefusal(
            (
                f"actuator eval needs the [trl] extra ({exc.name} is not installed): "
                f"{install_command('trl')}"
            )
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
        kv_cache=getattr(args, "kv_cache", None),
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


def _run_eval(args: argparse.Namespace) -> int:
    from actuator.eval.spec import EPISTEMIC, SAFETY, is_pack

    raw_kv = getattr(args, "kv_cache", None)
    if raw_kv is not None:
        from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

        args.kv_cache = normalize_kv_cache_mode(raw_kv)
    if getattr(args, "regrade", False):
        return regrade(args)
    if getattr(args, "verifier", None) is not None or getattr(args, "group_col", None) not in (
        None,
        "eval_name",
    ):
        raise ActuatorRefusal(
            "--verifier and --group-col choose how --regrade scores the answers a run saved: add "
            "--regrade (actuator eval RUN --regrade --verifier env:math-verify). Nothing was scored."
        )

    args.evals = _flatten_evals(list(args.evals or ()))
    want_redteam = bool(getattr(args, "redteam", False)) or (
        getattr(args, "redteam_pack", None) is not None
    )
    want_safety = SAFETY in args.evals
    want_epistemic = EPISTEMIC in args.evals
    want_behavioral = any(
        getattr(args, a, None) is not None
        for a in ("prompts", "rubric", "behavioral_pack", "boundary_pack", "calibrate_judge")
    ) or bool(getattr(args, "gate_behavior", False))
    harness = getattr(args, "harness", None)
    if harness is not None and str(harness).strip():
        q_flags = _active_quantized_flags(args)
        if q_flags:
            raise ActuatorRefusal(
                (
                    f"{', '.join(q_flags)} go with --eval quantized, not --harness. Drop "
                    f"{', '.join(q_flags)}. Nothing was judged."
                ),
                code="setting_unknown",
                facts={"settings": q_flags},
            )
        if getattr(args, "kv_cache", None) is not None:
            raise ActuatorRefusal(
                (
                    "With --harness, rollouts run on an OpenAI-compatible server rather than "
                    "local Transformers generation, so --kv-cache is not supported. Drop "
                    "--kv-cache. Nothing was judged."
                )
            )
        return _eval_harness(args)

    harness_only = [
        flag
        for flag, active in (
            ("--effort-frontier", (getattr(args, "effort_frontier", "off") or "off") != "off"),
            ("--k-attempts", getattr(args, "k_attempts", None) is not None),
            ("--llm-url", getattr(args, "llm_url", None) is not None),
            ("--reasoning-effort", getattr(args, "reasoning_effort", None) is not None),
        )
        if active
    ]
    if harness_only:
        one = len(harness_only) == 1
        raise ActuatorRefusal(
            f"{', '.join(harness_only)} {'goes' if one else 'go'} with --harness NAME. Leave "
            f"{'it' if one else 'them'} out, or pass --harness NAME with --eval harbor:<owner/repo> --against BASE --out DIR. Nothing was scored."
        )

    if not args.evals and not want_redteam and not want_behavioral:
        if args.data:
            args.evals = ["heldout"]
        else:
            raise ActuatorRefusal(
                "Name what to judge the model on with --eval: quantized, swarm, heldout (your own rows, with --data), "
                "safety, epistemic, a probe pack (format-invariants, refusals), lm-eval:<task>, "
                "--behavioral-pack/--prompts, or --redteam. Nothing was scored."
            )
    if "quantized" in args.evals or any(s in _QUANTIZED_EXTRAS for s in args.evals):
        allowed_quant = {"quantized", *_QUANTIZED_EXTRAS}
        others = [s for s in args.evals if s not in allowed_quant]
        if want_redteam:
            others.append("--redteam")
        if want_behavioral:
            others.append("behavioral flags")
        if others:
            raise ActuatorRefusal(
                f"--eval quantized (with optional long-context and agent-env) runs on its own: "
                f"it compares a quantized artifact with its 16-bit model, and {', '.join(others)} "
                f"judge{'s' if len(others) == 1 else ''} a model another way. Run them in a second `actuator eval`. Nothing was judged."
            )
        return _judge_quantized(
            args,
            run_kld=("quantized" in args.evals),
            long_context=("long-context" in args.evals),
            agent_eval=("agent-env" in args.evals),
        )

    q_flags = _active_quantized_flags(args)
    if q_flags:
        one = len(q_flags) == 1
        raise ActuatorRefusal(
            f"{', '.join(q_flags)} {'goes' if one else 'go'} with --eval quantized (or long-context/agent-env). "
            f"Drop {'it' if one else 'them'} or pass --eval quantized. Nothing was scored.",
            code="setting_unknown",
            facts={"settings": q_flags},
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
    return _eval_packs_transformers(args)


def _judge(args: argparse.Namespace) -> int:
    from actuator.audit.narrate import render_receipt_plain
    from actuator.audit.receipt import read_receipt, render_receipt
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.eval.judge import judge_model

    if args.against is None or args.out is None:
        raise ActuatorRefusal(
            (
                "Judging one model against another writes a receipt: give both --against "
                "ORIGINAL and --out DIR. Nothing was judged."
            )
        )
    if (
        any(v is not None for v in (args.device, args.dtype, args.tokenizer, args.batch_size))
        or args.chat_template
    ):
        raise ActuatorRefusal(
            "With --against, both models are scored as a run scores its own (the original's own precision on this machine's GPU, "
            "each with its own tokenizer), so --device, --dtype, --tokenizer, --batch-size and --chat-template are not read. Drop them. Nothing was judged."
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
        kv_cache=getattr(args, "kv_cache", None),
    )
    document = read_receipt(out)
    for line in [*render_receipt(document), "", *render_receipt_plain(document)]:
        print(line)
    print(f"  the whole record: actuator explain {out}")
    return EXIT_BLOCKED if document["ship_gate"]["blocks_export"] else EXIT_OK


def _measure(args: argparse.Namespace) -> int:
    from actuator.cli._main import EXIT_OK
    from actuator.eval.judge import measure_model

    if not Path(args.artifact).exists():
        raise ActuatorRefusal(f"{args.artifact}: no such file or directory; nothing was scored")
    if args.tokenizer is not None or args.chat_template or args.max_new_tokens != 24:
        raise ActuatorRefusal(
            "--tokenizer, --chat-template and --max-new-tokens set how packs alone are scored, with --device and --dtype given; "
            "otherwise the model is scored as a run scores it (its own tokenizer, raw text, 24 tokens). Nothing was scored."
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
        kv_cache=getattr(args, "kv_cache", None),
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
