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
``training.dtype`` or ``sft.dtype``, float32 on MPS when none is, else the checkpoint's
own), which the receipt's ship-gate evidence records as
``numerics``, with the profile's ``--max-new-tokens`` and chat-template
setting and its batch size (prompts are generated in left-padded batches: ``--batch-size``
at the receipt's ``numerics.batch_size``, the batch the run's measurements used: its
``evaluation.batch_size``, else ``actuator.eval.runtime.DEFAULT_BATCH_SIZE``, or 1 where its
placement put part of the model in this computer's memory, ``adapters.trl.measure``)
(``tests/eval/test_cli.py`` reproduces every ``format-invariants`` completion of a
``guard-sft`` run's export, scored on the CPU in bfloat16). Numerics matter: bf16-trained
weights scored in float32 can give other greedy completions.
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

from actuator.errors import ActuatorRefusal

__all__ = ["COMMAND", "HELP", "add_arguments", "run"]

COMMAND = "eval"
HELP = "score a saved model, or judge it against another, the way a run judges its own"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "artifact",
        help="a model or run directory: a run folder, its export-adapter or export-native, or another tool's",
    )
    parser.add_argument(
        "--eval",
        action="append",
        default=[],
        metavar="SPEC",
        dest="evals",
        help=(
            "what to judge it on: heldout (your rows, with --data), a probe pack "
            "(format-invariants, refusals, ...) or lm-eval:<task>; repeat for several"
        ),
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
    parser.add_argument("--json", action="store_true", help="print the evaluator's whole report")


def _resolve_artifact(path: str) -> str:
    """Resolve a bare run directory to its exported model/adapter folder; leave model dirs as-is."""
    model = Path(path)
    if (model / "config.json").is_file() or (model / "adapter_config.json").is_file():
        return path
    if model.is_dir():
        candidates: list[Path] = []
        if (model / "receipt.json").is_file():
            from actuator.audit.receipt import read_receipt

            exported = read_receipt(model).get("export") or {}
            recorded_path = exported.get("path") if exported.get("performed") else None
            if recorded_path:
                rec = Path(str(recorded_path))
                candidates.extend([rec, model / rec.name])
            kept = exported.get("kept") or {}
            if kept.get("path"):
                kept_p = Path(str(kept["path"]))
                candidates.extend([kept_p, model / kept_p.name])
        candidates.extend(
            [
                model / "export-native",
                model / "export-adapter",
                model / "export-native.scoring",
                model / "adapter",
            ]
        )
        for cand in candidates:
            if cand.is_dir() and (
                (cand / "config.json").is_file() or (cand / "adapter_config.json").is_file()
            ):
                return str(cand)
    return path


def run(args: argparse.Namespace) -> int:
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.eval.spec import is_pack

    if not args.evals:
        if args.data:
            args.evals = ["heldout"]
        else:
            raise ActuatorRefusal(
                "Name what to judge the model on with --eval: heldout (your own rows, with --data), "
                "a probe pack (format-invariants, refusals) or lm-eval:<task>. Nothing was scored."
            )
    args.artifact = _resolve_artifact(args.artifact)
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
            f'pip install "actuator-train[trl]"'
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
