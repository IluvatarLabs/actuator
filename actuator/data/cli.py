"""``actuator data {validate|split|generate|filter}``, in the CLI's registration shape.

``COMMAND``/``HELP``/``add_arguments``/``run`` are what ``actuator/cli/_main.py``
registers. A refusal raises :class:`~actuator.data.rows.DataRefusal` (exit 2 through the
CLI's handler); ``split`` also exits 2 when the training rows overlap an evaluation pack,
after writing the record that says so.
"""

from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path

from actuator.data.rows import (
    SHAPES,
    TARGETS,
    DataRefusal,
    Validated,
    near_duplicates,
    parse_columns,
    split,
    validate,
    write_split,
)
from actuator.errors import install_command

__all__ = ["COMMAND", "HELP", "SPLIT_DEFAULTS", "add_arguments", "run"]

COMMAND = "data"
HELP = "validate, split, generate or filter training rows (JSONL, CSV, Parquet or plain text)"

SPLIT_DEFAULTS = {"seed": 0, "dev": 0.1, "unseen": 0.1}
"""``split``'s defaults, the one home ``actuator train`` reads them from (it holds out the
development part only for ``training.select_best``, the one reader of those rows)."""
_KINDS = sorted({kind for kinds in SHAPES.values() for kind in kinds})
_FILTER_SAMPLES = 8
"""``data filter``'s answers per prompt: TRL 1.14.2's ``GRPOConfig.num_generations`` default
(``grpo_config.py:479-480``), the group GRPO samples, so a kept prompt is one whose group
would be neither all right nor all wrong."""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="data_command", required=True)
    check = sub.add_parser(
        "validate", help="map a file's rows to one TRL format and say which methods train on it"
    )
    check.add_argument("file")
    check.add_argument(
        "--method", choices=_KINDS, help="refuse unless this method trains on the rows"
    )
    check.add_argument(
        "--model",
        default=None,
        metavar="MODEL",
        help=(
            "also show the first row's tokens as MODEL's tokenizer lays them out for training "
            "on the actuator, trl and unsloth engines, each stretch marked trained or not trained "
            "(owner/name[@revision] or a model folder)"
        ),
    )
    cut = sub.add_parser(
        "split", help="write train/dev/unseen files and split.json; check them against --eval packs"
    )
    cut.add_argument("file")
    cut.add_argument("--out", required=True, help="the directory for the split files")
    cut.add_argument(
        "--method", choices=_KINDS, help="refuse unless this method trains on the rows"
    )
    cut.add_argument(
        "--columns",
        default=None,
        metavar="SRC=DST[,SRC=DST]",
        help=(
            f"name the columns to read, each as one of {', '.join(TARGETS)} or as itself; the "
            f"columns not named are not read. E.g. question=prompt,answer=completion"
        ),
    )
    cut.add_argument("--seed", type=int, default=SPLIT_DEFAULTS["seed"])
    cut.add_argument(
        "--dev",
        type=float,
        default=SPLIT_DEFAULTS["dev"],
        help=(
            "fraction of distinct rows held out for development, read only by "
            "training.select_best (0.1: a starting point, not a published rule; 0 holds none)"
        ),
    )
    cut.add_argument(
        "--unseen",
        type=float,
        default=SPLIT_DEFAULTS["unseen"],
        help="fraction of distinct rows held out unseen (0.1, likewise)",
    )
    cut.add_argument(
        "--eval",
        action="append",
        default=[],
        metavar="EVAL",
        help=(
            "an evaluation (a probe pack or lm-eval:<task>) whose test items the training rows "
            "must not contain (Tulu 3's check: an item more than half covered by 8-grams of one "
            "training prompt; a pack's item is its prompt, an lm-eval task's the text it "
            "declares for decontamination, else its prompt; repeatable; heldout has none to "
            "check)"
        ),
    )
    cut.add_argument(
        "--near-duplicates",
        type=float,
        nargs="?",
        const=0.9,
        default=None,
        metavar="THRESHOLD",
        help=(
            "leave out every row that is a near copy of an earlier one before splitting: its "
            "words' estimated similarity at least THRESHOLD (0.9, datasketch's MinHash LSH "
            "default); off unless given"
        ),
    )
    make = sub.add_parser(
        "generate",
        help="write rows with a local model, local CLI subscription, or API teacher",
    )
    make.add_argument(
        "spec",
        nargs="?",
        default=None,
        help="optional YAML generation spec (omit when passing --prompts and --teacher)",
    )
    make.add_argument(
        "--out",
        required=True,
        help="output directory for generated.jsonl or sft.jsonl/dpo.jsonl/paired_all.jsonl and generation.json",
    )
    make.add_argument(
        "--prompts",
        default=None,
        metavar="FILE",
        help="prompt list file (JSONL, JSON, CSV, or plain text) for teacher data generation",
    )
    make.add_argument(
        "--system-prompt",
        default=None,
        metavar="TEXT_OR_FILE",
        help="system prompt (inline text or @FILE) sent to the teacher",
    )
    make.add_argument(
        "--teacher",
        default=None,
        metavar="SPEC",
        help=(
            "teacher backend (vllm://http://localhost:8000/model, ollama/<model>, "
            "cli:claude, cli:codex, cli:agy, or API model)"
        ),
    )
    make.add_argument(
        "--with-student",
        default=None,
        metavar="MODEL",
        help="capture student base model replies beside teacher replies and emit dpo.jsonl",
    )
    make.add_argument(
        "--judge",
        default=None,
        metavar="SPEC",
        help="optional judge to filter accepted rows and verify teacher-over-student preference",
    )
    make.add_argument(
        "--rubric",
        default=None,
        metavar="TEXT_OR_FILE",
        help="optional rubric text or @FILE for judge filtering",
    )
    make.add_argument(
        "--eval-pack",
        action="append",
        default=[],
        metavar="PACK",
        dest="eval_packs",
        help="evaluation pack checked via 8-gram decontamination (repeatable; contaminated rows are dropped)",
    )
    make.add_argument(
        "--mask-pii",
        action="store_true",
        default=False,
        help="redact detected secrets and PII before sending prompts to a remote API or local CLI",
    )
    make.add_argument(
        "--documents",
        default=None,
        metavar="PATH",
        help=(
            "a PDF, Word, Markdown or text document, or a folder of them, whose text the rows "
            f"are written from (needs the documents extra: {install_command('documents')})"
        ),
    )
    make.add_argument(
        "--count",
        type=int,
        default=None,
        metavar="N",
        help=(
            "with --documents: the questions to write from each document, shared among its "
            "pieces (default 25, synthetic-data-kit's num_pairs)"
        ),
    )
    make.add_argument(
        "--best-of",
        type=int,
        default=1,
        metavar="N",
        help="answer each prompt N times and keep the answer --reward scores best (default 1)",
    )
    make.add_argument(
        "--reward",
        default=None,
        metavar="SPEC",
        help="what scores the answers for --best-of, in transform.reward's grammar",
    )
    make.add_argument(
        "--pairs",
        action="store_true",
        help="write the best and the worst answer as a preference pair (chosen, rejected)",
    )
    keep = sub.add_parser(
        "filter",
        help=(
            "keep the prompts a model solves sometimes but not always, the ones GRPO learns from"
        ),
    )
    keep.add_argument("data", help="the prompt rows to filter")
    keep.add_argument("--model", required=True, help="the model that answers them")
    keep.add_argument(
        "--reward", required=True, metavar="SPEC", help="what scores each answer (transform.reward)"
    )
    keep.add_argument(
        "--samples",
        type=int,
        default=_FILTER_SAMPLES,
        metavar="K",
        help=f"answers per prompt (default {_FILTER_SAMPLES}, GRPO's own group size)",
    )
    keep.add_argument(
        "--out",
        required=True,
        metavar="FILE",
        help="the file the kept rows go to; the counts are recorded beside it, in FILE.filter.json",
    )


def run(args: argparse.Namespace) -> int:
    if args.data_command == "generate":
        from actuator.data.generate import TEACHER_GENERATION_SCHEMA, generate
        from actuator.recipes.data import load_generate_spec

        loaded_spec = load_generate_spec(args.spec) if args.spec is not None else None
        if loaded_spec is None and args.prompts is None:
            raise DataRefusal(
                "Pass a YAML generation spec or --prompts FILE with --teacher SPEC."
            )
        record = generate(
            loaded_spec,
            args.out,
            source=str(args.spec or args.prompts),
            documents=args.documents,
            best_of=args.best_of,
            reward=args.reward,
            pairs=args.pairs,
            count=args.count,
            prompts_file=args.prompts,
            system_prompt=args.system_prompt,
            teacher=args.teacher,
            with_student=args.with_student,
            judge=args.judge,
            rubric=args.rubric,
            eval_packs=tuple(args.eval_packs or ()),
            mask_pii=bool(args.mask_pii),
        )
        if record.get("schema") == TEACHER_GENERATION_SCHEMA:
            print(
                f"generated {record['sft_rows']} SFT row(s)"
                + (
                    f" and {record['dpo_rows']} DPO pair(s)"
                    if record.get("student")
                    else ""
                )
                + f" from {record['total_prompts']} prompt(s) "
                + f"(rejected: {record['rejected']}, contaminated: {record['contaminated']}): "
                + f"{Path(args.out)}"
            )
            return 0
        print(
            f"generated {record['rows']} rows with {record['spec']['model']}: {Path(args.out) / 'generated.jsonl'}"
        )
        if record.get("unread"):
            print(
                f"  {record['unread']} of {record['of']} answers could not be read as the JSON "
                f"list of questions and answers the prompt asks for, and gave no rows"
            )
        return 0
    if args.data_command == "filter":
        from actuator.data.generate import filter_prompts, filter_record

        record = filter_prompts(
            args.data, model=args.model, reward=args.reward, samples=args.samples, out=args.out
        )
        other = record["all_alike"] - record["always_solved"] - record["never_solved"]
        print(
            f"kept {record['kept']} of {record['of']} prompts, the ones {args.model} solves "
            f"sometimes but not always: {args.out}"
        )
        print(
            f"  left out {record['always_solved']} it always solves and "
            f"{record['never_solved']} it never solves"
            + (
                f", and {other} whose answers all earned one reward, neither 0 nor 1"
                if other
                else ""
            )
            + f"; recorded in {filter_record(args.out)}"
        )
        return 0
    text = getattr(args, "columns", None)  # `validate` has no --columns
    columns = parse_columns(text) if text else None
    rows = validate(args.file, args.method, columns=columns)
    print(f"{rows.path}: {len(rows.rows)} rows, {rows.shape}; trains {', '.join(rows.methods)}")
    if args.data_command == "validate":
        if args.model:
            _show_tokens(rows, args.model, args.method)
        return 0
    return _split(rows, args, columns)


def _show_tokens(rows: Validated, model: str, method: str | None) -> None:
    """The first row's tokens as ``model``'s tokenizer lays them out for training
    (``actuator.adapters.trl.preview.masked_tokens``, imported here as ``generate`` imports its
    model code), in stretches marked trained or not trained, with the counts: Axolotl's
    ``preprocess --debug`` (``utils/tokenization.py:25-53``: each token marked by whether it
    trains, the input length and the trained count; one row by default, ``cli/args.py:13``),
    printed as quoted text, so a stretch's spaces and line breaks show."""
    try:
        from actuator.adapters.trl.preview import load_tokenizer, masked_tokens
    except ModuleNotFoundError as exc:
        raise DataRefusal(
            f"--model lays the rows out with the model's tokenizer, which needs the [trl] extra "
            f"({exc.name} is not installed): {install_command('trl')}"
        ) from exc
    shown = masked_tokens(rows.rows[0], rows.shape, load_tokenizer(model), method)
    for key, what in (("tokens", "chosen answer"), ("rejected_tokens", "rejected answer")):
        if key not in shown:
            continue
        tokens = shown[key]
        named = f"row 1's {what}" if rows.shape == "preference" else "row 1"
        print(
            f"  {named} as {model}'s tokenizer lays it out for training: {len(tokens)} tokens, "
            f"{sum(token['trained'] for token in tokens)} trained"
        )
        for trained, stretch in groupby(tokens, key=lambda token: token["trained"]):
            text = json.dumps("".join(token["text"] for token in stretch), ensure_ascii=False)
            print(f"    {'trained' if trained else 'not trained'}: {text}")
    if "note" in shown:
        print(f"  {shown['note']}")


def _split(rows, args: argparse.Namespace, columns: dict[str, str] | None = None) -> int:
    near = None
    kept = list(range(len(rows.rows)))
    if args.near_duplicates is not None:
        dropped = near_duplicates(rows.rows, shape=rows.shape, threshold=args.near_duplicates)
        kept = sorted(set(kept) - set(dropped))
        near = {"threshold": args.near_duplicates, "left_out": dropped}
        print(f"  left out {len(dropped)} near-duplicate rows (similarity {args.near_duplicates})")
    cut = split(
        [rows.rows[i] for i in kept],
        shape=rows.shape,
        seed=args.seed,
        dev=args.dev,
        unseen=args.unseen,
    )
    parts = {name: [kept[i] for i in indices] for name, indices in cut.items()}
    out = Path(args.out)
    record = write_split(
        rows,
        parts,
        out,
        source=str(rows.path.resolve()),
        seed=args.seed,
        fractions={"dev": args.dev, "unseen": args.unseen},
        evals=args.eval,
        columns=columns,
        near_duplicates=near,
    )
    contamination = record["contamination"]
    print(
        "  "
        + ", ".join(f"{name} {len(indices)}" for name, indices in parts.items())
        + f" rows: {out}"
    )
    overlap = {name: c for name, c in contamination.items() if c["status"] != "clean"}
    for name, check in overlap.items():
        print(
            f"  {name}: {check['status']}; {check['overlapping_items']} of its test items are more "
            f"than half covered by 8-grams of one prompt in source rows "
            f"{[parts['train'][i] for i in check['overlapping_rows']]} (largest share "
            f"{check['max_score']:.0%})"
            if check["status"] == "overlap"
            else f"  {name}: {check['status']}: {check['reason']}"
        )
    return 2 if overlap else 0
