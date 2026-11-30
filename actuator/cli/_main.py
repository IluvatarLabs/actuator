"""Argument parsing and dispatch. Stdlib argparse — no CLI framework dependency.

The two base dependencies buy the config surface and nothing else; a
third one to draw the subcommands argparse already draws would be a
dependency bought with a paragraph of prose.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import logging
import os
import re
import select
import shlex
import shutil
import signal
import sys
import time
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn

from actuator.cli import artifact as artifact_cli
from actuator.cli import chat as chat_cli
from actuator.cli._render import (
    explain_plain,
    labelled,
    render_account,
    render_plan,
    render_refusal,
    render_validation,
)
from actuator.data import cli as data_cli
from actuator.data import rows
from actuator.doors import abliterate_cli, merge_cli
from actuator.errors import (
    ActuatorRefusal,
    own_refusal_file,
    plain_error,
    refusal_record,
    relay_refusal,
    write_refusal,
)
from actuator.eval import cli as eval_cli
from actuator.packs.scaffold import KINDS as SCAFFOLD_KINDS
from actuator.recipes import named
from actuator.recipes.train import DEFAULT_EVAL, EXAMPLE, GOALS
from actuator.search import cli as search_cli
from actuator.server import cli as serve_cli

__all__ = ["COMMANDS", "build_parser", "main"]

EXIT_OK = 0
"""The command did what it was asked and the outcome is what it wanted."""

EXIT_REFUSED = 2
"""Actuator refused, and printed a rendered finding saying why.

The recipe was invalid, a requirement did not match a declared capability, or a
run directory already held a record. An operator can act on every one of these
without reading a stack trace."""

EXIT_BLOCKED = 2
"""The work completed and its verdict says do not proceed: the ship-gate blocked
the export, a workflow qualification or a search said ``not_qualified`` or
``failed``, or ``explain`` found the record's evidence tampered.

Deliberately the **same code** as a refusal. Both mean *"do not proceed, and the
reason is on your screen"*, which is the only distinction ``&& deploy`` can act
on; the receipt is where a script that cares about which one reads the verdict.
Splitting them would invite a shell one-liner to treat a blocked gate as a soft
failure."""

EXIT_CRASH = 3
"""Actuator itself failed and the run's verdict is **unknown**.

The one that has to be separate, so that to CI a defect in Actuator and a
working rule are never the same event. Exactly ``3`` means the tool broke, not
"anything >= 3": ``4`` is a completed outcome, not a defect. The traceback is
deliberately still printed, because a bug rendered as a polite refusal is
indistinguishable from a rule working, which is the confusion this repo exists
to remove."""

EXIT_INDETERMINATE = 4
"""Completed, verdict **indeterminate** (workflow and search surfaces).

Admitted; evaluation pending. Returned only by the workflow and search
surfaces — ``run-workflow``, ``search``, and ``explain`` over a workflow or
search directory — when the recorded status is ``indeterminate``: the work
finished, its evidence is saved (``qualification.json`` or ``search.json``),
and nothing selected an artifact for deployment. That is an expected
intermediate state (of the intake journey, or of a search that could not
choose), not an operator error, and folding it into ``2`` would force CI to
parse JSON to tell "fix your inputs" from "attach the evaluator next". An
integrity ``MISMATCH`` still wins at ``2``: tampered evidence outranks a
pending verdict. Recipe surfaces have a ``0``/``2`` contract — a receipt's
ship-gate verdict is binary by construction."""


_FILES = f"{', '.join(rows.SUFFIXES[:-1])} or {rows.SUFFIXES[-1]}"
"""The files the data step reads, in words (``rows.SUFFIXES``): ``train``'s help and refusal say
what the data step does, from its own list."""


COMMANDS: tuple[tuple[str, str], ...] = (
    (
        "train",
        (
            "write a recipe from your data (a model and a goal are optional), then run it to "
            "a receipt and a gate verdict"
        ),
    ),
    ("recipes", "list the named recipes `actuator train --recipe` applies, one line each"),
    ("run", "run a recipe end to end and write a receipt"),
    ("run-workflow", "run explicit local stages and qualify the exported artifact"),
    (
        "import-native-run",
        "pin a completed native run into a workflow without rerunning it",
    ),
    ("workflow-template", "emit a ready-to-edit native workflow template"),
    (
        "lock",
        "resolve a workflow's placeholder pins by computing the real digests",
    ),
    (
        "validate",
        (
            "dry preflight: bindings, declared-capability matching and refusals, "
            "without a plant"
        ),
    ),
    (
        "explain",
        (
            "check the recorded evidence of a receipt, a workflow qualification or "
            "a search, then render it; for a receipt, --json is the receipt, "
            "explained, for scripts and agents"
        ),
    ),
    (
        "watch",
        "follow a run as it writes its audit log: interventions as they land, sensors, rungs",
    ),
    ("resume", "train on from a stopped run's last checkpoint, into a new run directory"),
    ("stop", "ask a training run to stop at the end of a step, keep its model and judge it"),
    (chat_cli.COMMAND, chat_cli.HELP),
    (
        "export",
        (
            "write a trained model for where it will run: GGUF for Ollama or LM Studio (q4_k_m "
            "by default), torchao or llm-compressor for GPU serving, MLX, or the adapter alone"
        ),
    ),
    (
        "push",
        "upload a trained model to the Hugging Face Hub (private by default), with a model card",
    ),
    ("init", "scaffold a pip-installable pack"),
    ("packs", "list installed packs and validate their manifests"),
    (data_cli.COMMAND, data_cli.HELP),
    (eval_cli.COMMAND, eval_cli.HELP),
    (search_cli.COMMAND, search_cli.HELP),
    (merge_cli.COMMAND, merge_cli.HELP),
    (abliterate_cli.COMMAND, abliterate_cli.HELP),
    (serve_cli.COMMAND, serve_cli.HELP),
    ("ui", "open the web app in your browser: `actuator serve --open`"),
    ("doctor", "report this computer, its installed libraries and tools, and which models fit"),
)
"""**The one enumeration of the command set.**

Hand-written lists of the same fact start disagreeing the moment a command is
added. ``metavar`` and the *"a command is required (...)"* message are DERIVED
from this tuple; the ``handlers`` dict and the subparser calls remain literals."""


class _Parser(argparse.ArgumentParser):
    """argparse's parser, whose usage error (exit 2) is recorded as every refusal this CLI prints
    is (``errors.write_refusal``, :func:`_record`), its text and exit argparse's own: ``error``
    is the method argparse's documentation names for a subclass to override, and each
    subcommand's parser is made of this class (``add_subparsers``' ``parser_class``)."""

    def error(self, message: str) -> NoReturn:
        _record(ActuatorRefusal(f"{self.prog}: error: {message}"))
        super().error(message)


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="actuator",
        description=(
            "Fine-tune a language model on your own data, on your own machine, and find out "
            "whether it got better."
        ),
    )
    help_of = dict(COMMANDS)
    sub = parser.add_subparsers(
        dest="command", metavar="{" + ",".join(name for name, _ in COMMANDS) + "}"
    )

    train = sub.add_parser(
        "train",
        help=help_of["train"],
        description=(
            "Compile your data, and a model and a goal if you name them, into an ordinary "
            "recipe, write it to OUT/recipe.yaml with every default and why it was chosen as "
            "comments, and run it exactly as `actuator run OUT/recipe.yaml --out OUT` would. "
            "Only the data is needed: the model is picked for this computer's hardware, and OUT "
            "is a new directory under runs/."
        ),
    )
    data_help = (
        f"a local {_FILES} file, example:<name> for a dataset shipped with Actuator "
        f"(example:tiny-sft), or a Hub dataset id; give several to train on a mixture of them"
    )
    train.add_argument("data", nargs="*", default=[], metavar="DATA", help=data_help)
    # Also accepted as a flag, which the Job API passes once per dataset; its own dest, since an
    # absent optional positional writes its default over a value given under the same name.
    train.add_argument(
        "--data", dest="data_flag", action="append", default=None, metavar="DATA", help=data_help
    )
    train.add_argument(
        "--mix-weights",
        default=None,
        metavar="W1,W2,...",
        help=(
            "with several DATA: each one's share of the training mixture, in order, as "
            "datasets' interleave_datasets probabilities; each is split and checked on its own "
            "before they are mixed, and the mixture made is recorded"
        ),
    )
    train.add_argument(
        "--dev",
        type=float,
        default=None,
        metavar="F",
        help=(
            f"the fraction of distinct rows held out for development, read only by "
            f"training.select_best (default: {data_cli.SPLIT_DEFAULTS['dev']} with "
            f"training.select_best, else 0)"
        ),
    )
    train.add_argument(
        "--unseen",
        type=float,
        default=None,
        metavar="F",
        help=(
            f"the fraction of distinct rows held out unseen, which the trained model is judged "
            f"on against the original (default: {data_cli.SPLIT_DEFAULTS['unseen']})"
        ),
    )
    train.add_argument(
        "--model",
        default=None,
        help=(
            "model to train: owner/repo@revision or a local path (default: one picked for this "
            "computer's hardware)"
        ),
    )
    train.add_argument(
        "--columns",
        default=None,
        metavar="SRC=DST[,SRC=DST]",
        help=(
            f"name your data's columns to read, each as one of {', '.join(rows.TARGETS)} or as "
            f"itself; a mapping reads exactly the columns it names, and every other column is not "
            f"read. E.g. question=prompt,answer=completion"
        ),
    )
    train.add_argument(
        "--goal",
        choices=GOALS,
        default="auto",
        help=(
            "auto (default) reads the rows: preference pairs train with DPO, labelled "
            "completions with KTO, prompts alone with GRPO (with --reward), anything else "
            "with SFT"
        ),
    )
    train.add_argument(
        "--eval",
        default=DEFAULT_EVAL,
        metavar="EVAL",
        help=(
            f"what the trained model is judged on, against the original; the export is blocked "
            f"if it does worse (default: {DEFAULT_EVAL}). heldout: the rows held back from your "
            f"data; or a probe pack's name; or lm-eval:TASK"
        ),
    )
    # The named recipes (actuator/recipes/named): --recipe NAME, repeatable, and --NAME for
    # each; the ones that set the step budget are lengths, one at a time.
    train.add_argument(
        "--recipe",
        dest="recipes",
        action="append",
        choices=named.available(),
        metavar="NAME",
        help=(
            f"a named recipe ({', '.join(named.available())}; `actuator recipes` lists them); "
            f"give it again to compose them, a later one's keys replacing an earlier one's. "
            f"{named.DEFAULT} applies first when none given sets the step budget"
        ),
    )
    lengths = train.add_mutually_exclusive_group()
    for name in named.available():
        (lengths if name in named.modes() else train).add_argument(
            f"--{name}",
            dest="recipes",
            action="append_const",
            const=name,
            help=f"--recipe {name}: {named.about(name)}",
        )
    train.add_argument(
        "--teacher", default=None, help="the frozen teacher model (required by --goal distill)"
    )
    train.add_argument(
        "--full-finetuning",
        action="store_true",
        help=(
            "train every weight of the model, at the method's full-parameter defaults, instead of "
            "a LoRA adapter (the default); the recipe then declares no lora: and no quantization:"
        ),
    )
    train.add_argument(
        "--reward",
        default=None,
        metavar="REWARD",
        help=(
            "how the answers to prompt-only rows are scored (required by those rows, which "
            "train with GRPO, and by nothing else): PACK, a probe pack's score (not the --eval "
            "pack); trl:NAME, one of TRL's reward functions (trl:accuracy_reward); or "
            "FILE.py:FUNCTION, your own. Several, comma-separated, each with an optional =WEIGHT"
        ),
    )
    train.add_argument(
        "--out",
        default=None,
        help="a new or empty report directory; the data split and the recipe are written "
        "there before the run (default: runs/<data>-<date>-<time> here)",
    )
    train.add_argument(
        "--dry-run",
        action="store_true",
        help="print the recipe and write only the data split it names (OUT/data); train nothing",
    )
    train.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help=(
            "with --dry-run: print one JSON object instead, for scripts: the recipe, the command "
            "that runs it, the run directory, the memory estimate with each toggle's peak, and "
            "the refusal's record where train refuses (exit 2)"
        ),
    )
    named.add_flags(train)  # one flag per recipe key, from the schema's fields
    sub.add_parser("recipes", help=help_of["recipes"])

    # No prefix matching: `run --live` hands the command line, less `--live`, to the
    # run it starts, and an abbreviation (`--liv`) would start one that starts another.
    run = sub.add_parser("run", help=help_of["run"], allow_abbrev=False)
    run.add_argument("recipe", help="path to a recipe YAML")
    workflow = sub.add_parser("run-workflow", help=help_of["run-workflow"])
    workflow.add_argument("workflow", help="path to a bound workflow YAML or JSON")
    workflow.add_argument(
        "--report",
        default=None,
        metavar="DIR",
        help=(
            "write the qualification into this directory instead of the "
            "workflow's `report:` field (used by `actuator serve`)"
        ),
    )

    import_run = sub.add_parser(
        "import-native-run", help=help_of["import-native-run"]
    )
    import_run.add_argument("--host", required=True, help="native host or environment name")
    import_run.add_argument("--input-model", required=True, type=Path)
    import_run.add_argument("--input-tokenizer", required=True, type=Path)
    import_run.add_argument("--artifact", required=True, type=Path)
    import_run.add_argument(
        "--artifact-kind", required=True, choices=("deployment", "checkpoint")
    )
    import_run.add_argument("--tokenizer", required=True, type=Path)
    import_run.add_argument("--config", action="append", default=[], type=Path)
    import_run.add_argument("--data", action="append", default=[], type=Path)
    import_run.add_argument("--evidence", action="append", required=True, type=Path)
    import_run.add_argument("--output", required=True, type=Path)
    import_run.add_argument("--reason", required=True)
    import_run.add_argument(
        "--budget-seconds",
        default=None,
        type=float,
        help="wall-clock limit for identity verification only (default: 86400)",
    )

    workflow_template = sub.add_parser(
        "workflow-template", help=help_of["workflow-template"]
    )
    workflow_template.add_argument(
        "name",
        nargs="?",
        default=None,
        help="template name; omit to list what ships",
    )
    workflow_template.add_argument(
        "--out",
        default=None,
        help="write to this new file instead of stdout (an existing file is refused)",
    )

    lock = sub.add_parser("lock", help=help_of["lock"])
    lock.add_argument(
        "workflow", help="path to a workflow YAML or JSON with placeholder pins"
    )
    lock.add_argument(
        "--out",
        default=None,
        help="write the locked workflow to this new file instead of stdout "
        "(an existing file is refused)",
    )
    run.add_argument("--out", default=None, help="override the recipe's report directory")
    run.add_argument(
        "--no-cache",
        action="store_true",
        help="re-measure the reference even if a cached one matches",
    )
    run.add_argument(
        "--qualify-every",
        default=None,
        type=int,
        metavar="N",
        help=(
            "sample (fast PV, slow probe score) pairs every N optimizer steps "
            "into qualification-samples.json — the evidence the correlation gate "
            "consumes"
        ),
    )
    run.add_argument(
        "--live",
        action="store_true",
        help="follow the run in this terminal as it trains (`actuator watch`), then print its result",
    )
    run.add_argument(
        "--new-run-id",
        default=None,
        metavar="NAME",
        help=(
            "branch this run into <report>/NAME. A report directory that already "
            "holds a run's record is refused rather than overwritten (audit "
            "history is a tree, never rewritten)"
        ),
    )

    validate = sub.add_parser("validate", help=help_of["validate"])
    validate.add_argument("recipe", help="path to a recipe YAML")

    explain = sub.add_parser("explain", help=help_of["explain"])
    explain.add_argument(
        "run_dir",
        help=(
            "a report directory written by `actuator run`, `train`, "
            "`run-workflow` or `search`"
        ),
    )
    # The renderers explain mode ships. Each is a pure function of
    # the run's own bytes -- there is no model anywhere in this path, and the flags
    # choose a FORMAT rather than a narrator. `--json` is what an LLM (or a diff,
    # or jq) reads; `--md` is the same brief for a human; `--plain` is plain sentences.
    explain.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help=(
            "emit JSON: for a receipt, the receipt, explained (schema "
            "actuator.brief/v1); for a workflow or a search, its verified document"
        ),
    )
    explain.add_argument(
        "--md",
        dest="as_md",
        action="store_true",
        help=(
            "emit the receipt, explained, as Markdown (for a workflow or a "
            "search, the text rendering)"
        ),
    )
    explain.add_argument(
        "--plain",
        dest="as_plain",
        action="store_true",
        help=(
            "emit plain sentences: one per measured property, one for the verdict, "
            "one for the cost; every number is read from the document"
        ),
    )

    watch = sub.add_parser("watch", help=help_of["watch"])
    watch.add_argument(
        "report", help="a run's report directory, while it runs or after (`--out` or `report:`)"
    )

    resume = sub.add_parser(
        "resume",
        help=help_of["resume"],
        allow_abbrev=False,
        description=(
            "Train on from where RUN stopped: a new run directory, RUN's recipe as it ran with "
            "training.resume_from_checkpoint set to RUN's last checkpoint (in RUN/checkpoints, "
            "written every training.save_steps steps), on RUN's own split of the data. RUN is "
            "only read, never written."
        ),
    )
    resume.add_argument(
        "run", metavar="RUN", help="the directory of a run `actuator train` started (its --out)"
    )
    resume.add_argument(
        "--out",
        default=None,
        metavar="DIR",
        help="a new or empty directory for the resumed run (default: RUN-resumed, beside RUN)",
    )
    resume.add_argument(
        "--gpus",
        type=int,
        default=None,
        metavar="N",
        help=(
            "train on N GPUs (default: as many as RUN trained on, which its checkpoint records; "
            "another number changes how many examples each step trains on)"
        ),
    )
    stop = sub.add_parser("stop", help=help_of["stop"])
    stop.add_argument(
        "run",
        metavar="RUN",
        help="the run's directory (the --out of `actuator train` or `actuator run`)",
    )
    chat_cli.add_arguments(sub.add_parser(chat_cli.COMMAND, help=help_of[chat_cli.COMMAND]))
    # export and push are the export package's commands.
    artifact_cli.add_export_arguments(sub.add_parser("export", help=help_of["export"]))
    artifact_cli.add_push_arguments(sub.add_parser("push", help=help_of["push"]))

    init = sub.add_parser("init", help=help_of["init"])
    init.add_argument("kind", choices=list(SCAFFOLD_KINDS), help="what to scaffold")
    init.add_argument("name", help="the pack's name (lowercase, distribution-shaped)")
    init.add_argument("--dest", default=".", help="parent directory (default: here)")

    packs = sub.add_parser("packs", help=help_of["packs"])
    packs.add_argument("action", choices=["list"], help="what to do with the registry")

    # Commands other packages own: each module exposes COMMAND, HELP,
    # add_arguments and run, and imports nothing beyond the base install.
    data = sub.add_parser(data_cli.COMMAND, help=data_cli.HELP)
    data_cli.add_arguments(data)
    evaluate = sub.add_parser(eval_cli.COMMAND, help=eval_cli.HELP)
    eval_cli.add_arguments(evaluate)
    search = sub.add_parser(search_cli.COMMAND, help=search_cli.HELP)
    search_cli.add_arguments(search)
    merge = sub.add_parser(merge_cli.COMMAND, help=merge_cli.HELP)
    merge_cli.add_arguments(merge)
    abliterate = sub.add_parser(abliterate_cli.COMMAND, help=abliterate_cli.HELP)
    abliterate_cli.add_arguments(abliterate)
    serve = sub.add_parser(serve_cli.COMMAND, help=serve_cli.HELP)
    serve_cli.add_arguments(serve)
    ui = sub.add_parser("ui", help=help_of["ui"])
    serve_cli.add_arguments(ui)
    ui.set_defaults(open=True)  # `serve --open`: the browser opens once the server listens
    doctor = sub.add_parser("doctor", help=help_of["doctor"])
    doctor.add_argument(
        "--json", dest="as_json", action="store_true", help="print one JSON object, for scripts"
    )

    for p in (train, run):
        p.add_argument(
            "--gpus",
            type=int,
            default=1,
            metavar="N",
            help=(
                "train on N of this computer's GPUs: accelerate starts N processes with TRL's "
                "DDP config when the model fits one GPU, else its FSDP2 config (default: 1)"
            ),
        )
    for p in (train, run, resume):
        p.add_argument(
            "--fsdp-offload",
            action="store_true",
            help=(
                "with --gpus N: the GPUs share the model (FSDP2) and keep its parameters in CPU "
                "memory while it trains, so training fits where it would not on the GPUs alone, "
                "at some cost in speed (accelerate's --fsdp_offload_params); the measurements "
                "before and after training load the model whole, on the GPUs first and the rest "
                "in this computer's memory, more slowly"
            ),
        )
    # Only the commands that read it: a flag accepted and then ignored is a setting its
    # author believes is on. `export` adds its own (cli/artifact.py).
    every = (
        "a line as each stage ends until the trained model is measured, the full report, the "
        "libraries' warnings, and on a terminal a line of the loss, learning rate, speed and "
        "memory as it trains"
    )
    for p, effect in (
        (
            train,
            (
                f"print every detail instead of the short account: the recipe with the reason "
                f"for each setting, the memory estimate, {every}"
            ),
        ),
        (run, f"print every detail instead of the short account: {every}"),
        (
            resume,
            f"print every detail instead of the short account: the recipe it writes, {every}",
        ),
        (validate, "also print the compiled control system"),
        (explain, "also print each evidence bundle's comparison and the probe packs' provenance"),
    ):
        p.add_argument("-v", "--verbose", action="store_true", help=effect)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns a process exit code; never raises for user error.

    The scheme, and it is a contract CI may rely on:

    ``0``   success — the command ran and the outcome is the one it wanted.
    ``2``   **refused or blocked**. Actuator declined, and a rendered finding
            naming the recipe key is on stderr; or the work completed and the
            ship-gate blocked the export, or a workflow qualification or a
            search said not_qualified/failed, or ``explain`` found the record
            tampered. All mean "do not proceed"; the receipt, qualification or
            search.json distinguishes them for anything that needs to know
            which.
    ``3``   **crash** — exactly 3, never a range. Actuator itself failed and
            this run's verdict is unknown. The traceback is printed rather
            than swallowed.
    ``4``   **indeterminate** — completed, verdict indeterminate (workflow
            and search surfaces): the qualification is "admitted; evaluation
            pending", or the search chose nothing. An integrity MISMATCH still
            exits 2.

    ``1`` is deliberately unused: a code that meant both "the gate blocked" and
    "an uncaught exception" would make a defect and a working rule the same event
    to a shell.

    Ctrl-C in ``train``, ``run`` or ``resume`` returns no code: after its lines the
    process ends at once by SIGINT, as a program Ctrl-C stopped does (:func:`_end_by_ctrl_c`).
    A dry run, which trains nothing, prints none and returns 130.

    A command that finds that the program reading its output has gone (``actuator ... | head``)
    returns no code either: it writes nothing more to that output and ends by SIGPIPE, as a
    program whose reader left does (a shell reads 141). While ``train``, ``run`` or ``resume``
    is training, the run is stopped first, as Ctrl-C stops it; one started with ``run --live``
    can go on, and so can one where this process ignores SIGINT, which is then left unmeasured.
    Where something this process runs that writes to the same output meets it first, that
    reports it in its own way instead (a ``-v`` training stage ends on it, and the run's verdict
    is then unknown).
    """
    try:
        try:
            code = _command(argv)
        finally:  # what is still held is written here, under the rule below, not at exit
            for stream in (sys.stdout, sys.stderr):
                # Passed over as Python's exit passes over it: None when Python started with that
                # descriptor closed, or closed since.
                if stream is not None and not getattr(stream, "closed", False):
                    stream.flush()
        from actuator.cli import launch

        if launch.inside_launch():
            # Python's own last collection, at its exit, comes once the daemon threads have stopped,
            # and a container task set's environments (TRL's `HarborEnv`) wait in their finalizer
            # for an answer from one: left to it, they hold a training stage open for good. Here
            # the threads still answer, and the trainer that holds the environments can go: what
            # ended the stage is printed and dropped (an exception still raised passes this by).
            gc.collect()
        return code
    except BrokenPipeError:
        # A write to this process's own stdout or stderr found no reader: each write that can
        # raise this here is such a write, and a command's own error passes the defect branch
        # only once `_reader_gone` says so. The `finally` blocks it unwound have run, as for any
        # error; the end is at once, by the signal's default action, whatever SIGINT's state.
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGPIPE)
        return 128 + signal.SIGPIPE  # if the signal has not ended it yet


def _reader_gone(*fds: int) -> bool:
    """Whether the reader of any of the descriptors ``fds`` has gone: this process's stdout and
    stderr (1 and 2), asked after a ``BrokenPipeError``, and the progress's output, asked each
    time its thread wakes (``live.progress``). macOS refuses a write of nothing to a pipe whose
    reader has gone (and to a socket whose peer has), and Linux marks such a pipe (``POLLERR``).
    Where neither says so, the answer is no."""
    poller = select.poll()
    for fd in fds:
        try:
            os.write(fd, b"")
        except BrokenPipeError:
            return True
        except OSError:  # closed, or not writable now: not a reader that has gone
            pass
        poller.register(fd, 0)
    return any(events & select.POLLERR for _, events in poller.poll(0))


def _command(argv: list[str] | None) -> int:
    """The command line parsed and its command run, with the codes :func:`main` gives."""
    # Nothing is reported anywhere by default. huggingface_hub (and TRL's ping through it)
    # and vLLM read DO_NOT_TRACK (huggingface_hub 1.32.0 constants.py:243-247, once, when it is
    # imported; vLLM 0.30.0 envs.py:815-819), so it is set before anything here imports them,
    # and every process this one starts inherits it. A value the user set stands.
    os.environ.setdefault("DO_NOT_TRACK", "1")
    from actuator.cli import launch

    # The refusal's record (ACTUATOR_REFUSAL_FILE) says why this command ended: owned here, so
    # the commands this one starts write theirs aside (`errors.own_refusal_file`). A training
    # stage's processes write to the file their launcher gave them.
    if not launch.inside_launch():
        own_refusal_file()
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        # argparse writes its own message and calls sys.exit. Returning the code
        # instead keeps this function's contract -- "returns a process exit code;
        # never raises for user error" -- literally true, which is also what makes
        # the entry point testable without a subprocess.
        #
        # Not `exc.code or EXIT_REFUSED`: that maps argparse's SystemExit(0) to 2,
        # because 0 is falsy, so `actuator --help` would report a refusal and
        # `actuator --help && echo ok` print nothing. A parse error is a refusal;
        # --help is a success.
        return int(exc.code) if isinstance(exc.code, int) else EXIT_REFUSED
    if args.command is None:
        parser.print_usage(sys.stderr)
        required = f"a command is required ({', '.join(name for name, _ in COMMANDS)})"
        print(f"error: {required}", file=sys.stderr)
        _record(ActuatorRefusal(required))
        return EXIT_REFUSED

    # The command line as typed: `run --live` hands it, less `--live`, to the run it starts.
    args.argv = list(sys.argv[1:] if argv is None else argv)
    verbose = bool(getattr(args, "verbose", False))
    if args.command in _QUIET and not verbose and not launch.inside_launch():
        # Python's own switches, per command, no list of libraries: what any library logs is
        # not printed, nor what it warns (routed into logging, `logging.captureWarnings`), unless
        # the user's own -W or PYTHONWARNINGS asks for warnings (the `warnings` module's
        # "Overriding the default filter"). A training stage keeps both: its output is the run's
        # log (`launch.TRAINING_LOG`).
        if not sys.warnoptions:
            logging.captureWarnings(True)
        logging.disable(logging.CRITICAL)
    else:
        logging.basicConfig(
            level=logging.INFO if verbose else logging.WARNING,
            format="%(levelname)s %(name)s: %(message)s",
        )

    handlers = {
        "train": _cmd_train,
        "recipes": _cmd_recipes,
        "validate": _cmd_validate,
        "run": _cmd_run,
        "resume": _cmd_resume,
        "stop": _cmd_stop,
        "run-workflow": _cmd_run_workflow,
        "import-native-run": _cmd_import_native_run,
        "workflow-template": _cmd_workflow_template,
        "lock": _cmd_lock,
        "explain": _cmd_explain,
        "watch": _cmd_watch,
        chat_cli.COMMAND: chat_cli.run,
        "export": artifact_cli.export,
        "push": artifact_cli.push,
        "init": _cmd_init,
        "packs": _cmd_packs,
        "data": data_cli.run,
        "eval": eval_cli.run,
        "search": search_cli.run,
        "serve": serve_cli.run,
        "ui": serve_cli.run,
        "doctor": _cmd_doctor,
        merge_cli.COMMAND: merge_cli.run,
        abliterate_cli.COMMAND: abliterate_cli.run,
    }
    try:  # Ctrl-C, from here to the end, wherever it lands: the outer `except`
        try:
            code = handlers[args.command](args)
        except ActuatorRefusal as exc:
            # THE refusal family. One marker class, membership declared at the raise
            # site, never inferred from a builtin base: catching builtin types such as
            # `(ValueError, KeyError, FileNotFoundError)` is wrong in BOTH directions at
            # once, rendering an internal KeyError as a polite refusal at exit 2 while
            # PreflightError -- a RuntimeError, and the most operator-actionable event
            # this tool produces -- would exit 1 with a traceback.
            for line in render_refusal(exc, _origin_map(args), verbose=verbose):
                print(line, file=sys.stderr)
            _record(exc)
            return EXIT_REFUSED
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # this branch is what makes the map total
            if isinstance(exc, BrokenPipeError) and _reader_gone(1, 2):
                raise  # this process's own output has no reader: `main` ends it
            plain = plain_error(exc)
            if plain is not None:  # the user's to fix: what happened and what to do, no traceback
                if getattr(args, "verbose", False):
                    traceback.print_exc()
                print(f"error: {plain}", file=sys.stderr)
                _record(exc)
                return EXIT_REFUSED
            # The traceback is deliberately printed rather than swallowed
            # (actuator/cli/__init__.py): a defect rendered as a polite refusal is
            # indistinguishable from a rule working. Printing it HERE and returning is
            # also the only way EXIT_CRASH can be produced at all -- the console-script
            # wrapper pip generates is `sys.exit(main())`, so an exception that escapes
            # this function can only ever become exit 1.
            traceback.print_exc()
            print(
                "actuator: INTERNAL ERROR. This is a defect in Actuator, not a refusal, "
                "and this run's verdict is UNKNOWN. Do not read the exit code as a "
                "verdict about your recipe.",
                file=sys.stderr,
            )
            return EXIT_CRASH

        if not isinstance(code, int):
            # A handler that fell off its end returns None, and `sys.exit(None)` is
            # exit 0 -- a crash reported as a success.
            print(
                f"actuator: INTERNAL ERROR — {args.command} returned {code!r}, not an "
                f"exit code.",
                file=sys.stderr,
            )
            return EXIT_CRASH
        return code
    except KeyboardInterrupt as exc:
        if args.command not in _STOPPED_BY_CTRL_C:
            raise
        if getattr(args, "dry_run", False):  # nothing trained; `_cmd_train` removed what it wrote
            return 128 + signal.SIGINT
        # Ignored while the lines are read and printed, so none is cut short or made false; then
        # the end at once. Inline, so none lands between here and the change (`signal.signal`
        # raises one already on its way before changing the handler, and the loop takes it).
        while True:
            try:
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                break
            except KeyboardInterrupt:
                continue
        # Ctrl-C ends a run with Actuator's own lines, read from its folder, and no traceback; a
        # training stage ends silently (the process that started it speaks for both), and so
        # does `run --live`, whose run spoke.
        if not isinstance(exc, _RunStopped) and not launch.inside_launch():
            for line in _stopped(args):
                print(line)
        return _end_by_ctrl_c()


def _record(exc: BaseException) -> None:
    """The refusal's record of a refusal or failure this command printed, for a program that
    acts on it (``errors.write_refusal``; the terminal's text is unchanged). Not in a training
    stage's processes: there the writer rank records it beside ``flows.REFUSED_FILE``
    (``flows._record_launched_refusal``), the one sentence the launcher prints."""
    from actuator.cli import launch

    if not launch.inside_launch():
        write_refusal(exc)


_QUIET = ("train", "run", "resume", "export", chat_cli.COMMAND)
"""The commands whose own process prints only Actuator's lines (without ``-v``, for the four
that take it; ``chat`` has none): what a library logs or warns there is not printed (``main``).
For ``train``, ``run`` and ``resume`` the programs a run starts write to the run's log
(``launch.TRAINING_LOG``); ``export --gguf`` keeps its tools' output in a log of its own. No other
command hides what its libraries write: ``serve`` and ``ui`` print the server's own warnings and
errors through ``logging``."""

_STOPPED_BY_CTRL_C = ("train", "run", "resume")
"""The commands Ctrl-C ends with Actuator's own lines and no traceback (:func:`_stopped`)."""


class _RunStopped(KeyboardInterrupt):
    """Ctrl-C in ``run --live``, whose run said what it kept (its output is shown):
    ``main`` then prints nothing more."""


def _stopped(args: Any) -> list[str]:
    """What Ctrl-C left of a run and how to go on, read from the folder the command claimed for
    it, ``args.claimed`` (``train`` and ``resume`` claim theirs before the run starts,
    ``actuator run`` as it starts, in ``launch.relaunch``; none, or one emptied again by ``train``'s
    or ``resume``'s own removal, means nothing was trained). Where training was: the last row of
    ``metrics.jsonl``, which the trainer writes every few steps, and before its first, whether
    training had started (:func:`_training_began`); once training had ended, the
    adapter or the copy of the model to measure, which the training stage writes before
    ``trained.json``, or ``trained.json``; ``final-completions.json`` once the trained model was
    measured; ``receipt.json`` once the run had ended. Then the folder and its last checkpoint, and the next step as it works when
    pasted: ``actuator resume RUN`` where RUN holds the ``recipe.yaml`` it reads (``train``'s and
    ``resume``'s folders), else, for a recipe of the user's own, the key that resumes it, as
    ``resume``'s refusal says; with no checkpoint, ``resume`` again of the run a stopped ``resume``
    started from, or the same command, into a new folder where this one is no longer usable
    (``train`` refuses a non-empty ``--out``, ``claim_run_dir`` a folder holding a run's record).
    Ctrl-C keeps no judged model: ``actuator stop`` is what stops a run and keeps what it learnt."""
    import json

    import yaml

    from actuator.cli import launch
    from actuator.recipes.flows import (
        ADAPTER_DIR,
        PHASES_FILE,
        PROGRESS_FILE,
        RUN_ARTIFACTS,
        SCORED_EXPORT,
        TRAINED_FILE,
    )
    from actuator.recipes.train import RECIPE_FILENAME

    folder = getattr(args, "claimed", None)
    if folder is None or not folder.is_dir() or not any(folder.iterdir()):
        return [
            *labelled("Stopped", ["before training began; nothing was trained"]),
            *labelled("Next", ["the same command again"]),
        ]
    if (folder / "receipt.json").is_file():  # it had ended
        return labelled("Next", [explain_plain(folder)])
    last: dict[str, Any] = {}
    rows = folder / PROGRESS_FILE
    for line in rows.read_text(encoding="utf-8").splitlines() if rows.is_file() else ():
        try:
            row = json.loads(line)
        except ValueError:  # a row being written
            continue
        if isinstance(row, dict) and isinstance(row.get("step"), int):
            last = row
    total = last.get("max_steps")
    step = f"step {last.get('step')}" + (f" of {total}" if isinstance(total, int) else "")
    checkpoint = _last_checkpoint(folder / launch.CHECKPOINTS_DIR)
    if (folder / "final-completions.json").is_file():  # the trained model's measurement
        what = "after training and measuring your model, before its result was written"
    elif any((folder / name).exists() for name in (TRAINED_FILE, ADAPTER_DIR, SCORED_EXPORT)):
        at = f" ({step})" if last else ""
        what = f"after training{at}, before your model was measured, so it was not judged"
    elif last or checkpoint is not None:  # a checkpoint can come before the first row
        reached = step if last else f"step {checkpoint.name.split('-')[-1]}"
        what = f"training after {reached}; your model was not measured or judged"
    elif _training_began(folder / PHASES_FILE):
        what = "before training's first steps were counted; no model was saved"
    else:  # the original model's download or measurement, before training
        what = "before training began; no model was saved"
    # `actuator resume` refuses no checkpoint, so the run it started from has one.
    origin = (
        _last_checkpoint(Path(args.run) / launch.CHECKPOINTS_DIR)
        if args.command == "resume"
        else None
    )
    if checkpoint is not None:
        at = checkpoint.name.split("-")[-1]
        kept = f"{folder}, and its checkpoint at step {at}"
        if (folder / RECIPE_FILENAME).is_file():  # what `actuator resume` reads
            then = f"actuator resume {folder}   (trains on from step {at})"
        else:  # a recipe of the user's own (`actuator run`), as resume's refusal says
            then = (
                f"{_resume_by_recipe(args.recipe, checkpoint.resolve())} "
                f"(it trains on from step {at})"
            )
    elif origin is not None:
        at = origin.name.split("-")[-1]
        kept = f"{folder}, with no checkpoint of its own; {args.run} keeps its checkpoint at step {at}"
        then = f"actuator resume {args.run}   (trains on from step {at})"
    else:
        # What the run was set to save, from its own record: the recipe `train` writes into its
        # folder, flags and named recipes included (as `launch.trains_to_end` reads its engine).
        written = folder / RECIPE_FILENAME
        document = yaml.safe_load(written.read_text(encoding="utf-8")) if written.is_file() else {}
        every = ((document or {}).get("training") or {}).get("save_steps")
        if every:  # it saves checkpoints and stopped before its first
            kept = (
                f"{folder}, but no checkpoint had been saved yet (it saves one every {every} "
                f"steps)"
            )
        else:
            save = " (--save-steps N saves one every N steps)" if args.command == "train" else ""
            kept = f"{folder}, but no checkpoint to resume from{save}"
        reusable = args.command == "run" and not any(
            (folder / name).exists() for name in RUN_ARTIFACTS
        )
        then = (
            "the same command again"
            if reusable
            else "start over: the same command, with --out set to a new folder"
        )
    return [*labelled("Stopped", [what]), *labelled("Kept", [kept]), *labelled("Next", [then])]


def _training_began(phases: Path) -> bool:
    """Whether the run's phase record (``flows.PHASES_FILE``) holds its training's start: with no
    step counted, a run stopped before then was downloading or measuring the original model."""
    import json

    for line in phases.read_text(encoding="utf-8").splitlines() if phases.is_file() else ():
        try:
            row = json.loads(line)
        except ValueError:  # a row being written
            continue
        if isinstance(row, dict) and row.get("phase") == "train":
            return True
    return False


def _resume_by_recipe(recipe: object, checkpoint: object) -> str:
    """How a recipe of the user's own trains on from ``checkpoint``, in the one wording the
    ``Next`` line Ctrl-C prints (:func:`_stopped`) and ``resume``'s refusal share. The key goes
    under the recipe's ``training:``, where the loader reads it (it reads no dotted name), and is
    set rather than added: YAML keeps the last of a repeated key without a word. A space, never
    punctuation, follows the checkpoint's path, so it is copied whole."""
    return (
        f"in {recipe}, under training:, set resume_from_checkpoint: {checkpoint} and run it "
        f"with a new --out"
    )


def _end_by_ctrl_c() -> int:
    """End this process at once, as Ctrl-C ends a program that stopped for it: by SIGINT itself,
    the default action restored and the signal sent again, so a shell reads 130 and a caller a
    death by SIGINT, as ``launch.stops_on_sigterm`` ends by SIGTERM. No exit handler runs and no
    thread a library left running is waited for. What was printed is flushed first."""
    sys.stdout.flush()
    sys.stderr.flush()
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGINT)
    return 128 + signal.SIGINT  # if the signal has not ended it yet


def _origin_map(args: Any) -> dict[str, str]:
    """The compiled origin map, when this command has one and it is loadable.

    Best-effort by construction: the refusal being rendered may *be* the reason
    the recipe will not compile, so a second failure here is not interesting and
    an empty map renders the message unchanged.
    """
    recipe = getattr(args, "recipe", None)
    if not recipe:
        return {}
    try:
        return dict(_compile(args).origin)
    except ActuatorRefusal:
        # The refusal being rendered may BE the reason this will not compile.
        return {}
    except Exception:
        logging.getLogger(__name__).debug("origin map unavailable", exc_info=True)
        return {}


def _compile(args: Any) -> Any:
    from actuator.recipes.compile import compile_recipe
    from actuator.recipes.schema import load_recipe

    return compile_recipe(load_recipe(args.recipe))


def _cmd_validate(args: Any) -> int:
    from actuator.contract import build

    # THE validation sequence lives in `flows.validate_document` — one
    # composition, so a check added there protects every caller.
    from actuator.recipes.flows import validate_document
    from actuator.recipes.schema import load_recipe

    compiled, report = validate_document(load_recipe(args.recipe))
    # Built twice on purpose, and cheaply: `preflight_only` owns the lint verdict
    # (including the no-host note that says what was *not* checked), and deriving
    # that verdict a second time here would be two derivations of one fact. The
    # assembly is only used for its bindings, which is the thing preflight does
    # not return.
    # A recipe with control omitted has no control system to assemble.
    bindings = (
        () if compiled.control_omitted else build(compiled.config, host=None, strict=False).bindings
    )

    for line in render_validation(compiled, bindings, report):
        print(line)
    if args.verbose:
        import yaml

        print("\n  COMPILED AHC RECIPE (what actuator.contract.build receives)")
        print(yaml.safe_dump(compiled.config, sort_keys=True, default_flow_style=False))
    return EXIT_OK if getattr(report, "ok", True) else EXIT_REFUSED


def _cmd_run_workflow(args: Any) -> int:
    from actuator.cli import launch
    from actuator.recipes.workflow import render_workflow_result, run_workflow

    # Each recipe stage runs in its own process group, which a cancel's SIGTERM to this job's
    # group does not reach: raised here instead, the workflow's `finally` stops the stage's
    # group, and this process then ends by the signal (a cancelled job), as `_cmd_run` does.
    with launch.stops_on_sigterm():
        result = run_workflow(args.workflow, report=args.report)
    for line in render_workflow_result(result):
        print(line)
    return _workflow_exit(result)


def _workflow_exit(result: dict[str, Any]) -> int:
    """A workflow qualification's exit: qualified 0; "admitted; evaluation pending"
    is an expected intermediate state of the intake journey, not a stop sign (4);
    not_qualified/failed remain 2."""
    if result.get("status") == "qualified":
        return EXIT_OK
    if result.get("status") == "indeterminate":
        return EXIT_INDETERMINATE
    return EXIT_BLOCKED


def _cmd_import_native_run(args: Any) -> int:
    """``actuator import-native-run`` — the packaged completed-run importer.

    The same function the checkout example calls; a refusal is rendered by
    ``main`` at exit 2 like every other operator error. The output ends with
    the exact next command because the journey is import → run → understand →
    consume, and each step should name the next one.
    """
    from actuator.recipes.intake import (
        INTAKE_VERIFICATION_BUDGET_SECONDS,
        import_native_run,
    )

    written = import_native_run(
        host=args.host,
        input_model=args.input_model,
        input_tokenizer=args.input_tokenizer,
        artifact=args.artifact,
        artifact_kind=args.artifact_kind,
        tokenizer=args.tokenizer,
        config=tuple(args.config),
        data=tuple(args.data),
        evidence=tuple(args.evidence),
        output=args.output,
        reason=args.reason,
        budget_seconds=(
            INTAKE_VERIFICATION_BUDGET_SECONDS
            if args.budget_seconds is None
            else args.budget_seconds
        ),
    )
    print(f"  imported native run into {Path(written['workflow']).parent}")
    print(f"    run result   {written['run_result']}")
    print(f"    workflow     {written['workflow']}")
    print(f"  next: actuator run-workflow {written['workflow']}")
    return EXIT_OK


def _cmd_workflow_template(args: Any) -> int:
    """``actuator workflow-template`` — ship the starting point, don't hide it.

    No name lists what exists; a name prints the template so it can be piped or
    read; ``--out`` writes a NEW file only. ``open(x)`` is the whole overwrite
    guard: exclusive create refuses an existing path in the same call that
    would have clobbered it.
    """
    from actuator.recipes import templates

    if not args.name:
        print("  available workflow templates:")
        for name in templates.available():
            print(f"    {name}")
        print("  emit one with: actuator workflow-template <name> [--out FILE]")
        return EXIT_OK
    text = templates.read(args.name)
    if args.out is None:
        print(text, end="")
        return EXIT_OK
    out = Path(args.out)
    _write_new_file(out, text)
    locked = out.with_name(out.stem + ".locked" + out.suffix)
    print(f"  wrote {out}")
    print(f"  edit the placeholder paths, then: actuator lock {out} --out {locked}")
    print(f"  and run: actuator run-workflow {locked}")
    return EXIT_OK


def _write_new_file(out: Path, text: str) -> None:
    """Exclusive create: ``open(x)`` is the whole overwrite guard.

    A missing parent directory or a permission problem is the operator's path
    to fix, not an Actuator defect — exit 2, never 3.
    """
    try:
        with out.open("x") as stream:
            stream.write(text)
    except FileExistsError:
        raise ActuatorRefusal(
            f"--out already exists, not overwriting: {out}. Actuator writes a new "
            f"file and never replaces one; choose a new --out path, or omit --out "
            f"to print to stdout."
        ) from None
    except OSError as exc:
        raise ActuatorRefusal(
            f"--out is not writable: {out}: {exc.strerror or exc}. Choose a path in "
            f"an existing directory you can write to, or omit --out to print to "
            f"stdout."
        ) from exc


def _cmd_lock(args: Any) -> int:
    """``actuator lock`` — pins as a compile step.

    The manifest→lockfile convention every package manager uses: the authoring
    document names paths and carries placeholder digests; ``lock`` computes
    each digest from the named bytes and emits the same ``WorkflowSpec`` with
    the pins resolved. No new format. Digests already filled in are left
    untouched — lock computes, ``run-workflow`` verifies.
    """
    from actuator.recipes.lock import lock_workflow

    locked = lock_workflow(args.workflow)
    if args.out is None:
        print(locked["text"], end="")
        return EXIT_OK
    out = Path(args.out)
    _write_new_file(out, locked["text"])
    print(f"  wrote {out}")
    print(
        f"  resolved {len(locked['resolved'])} placeholder pin(s); "
        f"{len(locked['unchanged'])} already-pinned digest(s) left untouched"
    )
    print(f"  next: actuator run-workflow {out}")
    return EXIT_OK


def _cmd_recipes(args: Any) -> int:
    """``actuator recipes``: the named recipes, one line each, read from their files."""
    names = named.available()
    print(f"  named recipes: actuator train --recipe NAME (or --NAME); {named.DEFAULT} is the default")
    for name in names:
        keys = " ".join(f"{key}={named.as_yaml(value)}" for key, value in named.read(name).items())
        print(f"    {name:<{max(map(len, names))}}  {named.about(name)}  [{keys}]")
    print("  each key also has its own flag, which overrides them: actuator train --help")
    return EXIT_OK


def _cmd_train(args: Any) -> int:
    """``actuator train`` (:func:`_train`), or with ``--dry-run --json`` its preview as one JSON
    object on stdout, ``{"recipe", "settings", "split", "command", "out", "estimate",
    "refused"}``: the recipe text ``train`` would write, each key it set with the reason its
    comments give (``train.settings``, read from those comments), the counts of the split the
    dry run wrote (``{"train", "dev", "unseen"}``, from its ``split.json``), the command that
    runs the recipe, the run directory, the memory estimate
    (``memory.summary``: the peak, what it is of, each toggle's peak; ``null`` where none can be
    made, said on stderr as the dry run's text says it) and ``null``, exit 0; or, where ``train``
    refuses (every check it makes before anything runs, the launch's checks before its download
    among them, ``launch.check_before_download``, on the same cards), the refusal's record
    (``errors.refusal_record``) in ``refused`` and ``null`` for the rest, since nothing would run,
    exit 2. What the libraries print meanwhile goes to stderr, so stdout holds the object
    alone."""
    import json

    if not getattr(args, "as_json", False):
        return _train(args)
    if not args.dry_run:
        raise ActuatorRefusal(
            "--json goes with --dry-run: it prints the preview of a run instead of starting it. "
            "Add --dry-run, or leave out --json. Nothing was written."
        )
    preview: dict[str, Any] = dict.fromkeys(
        ("recipe", "settings", "split", "command", "out", "estimate", "refused")
    )
    try:
        with contextlib.redirect_stdout(sys.stderr):
            _train(args, preview)
    except ActuatorRefusal as exc:
        preview["refused"] = refusal_record(exc)
        _record(exc)  # the exit's record too, as every exit 2 that refuses has one
    except Exception as exc:
        if plain_error(exc) is None:  # Actuator's own defect: the crash path, as without --json
            raise
        preview["refused"] = refusal_record(exc)
        _record(exc)
    print(json.dumps(preview, indent=2))
    return EXIT_OK if preview["refused"] is None else EXIT_REFUSED


def _train(args: Any, preview: dict[str, Any] | None = None) -> int:
    """``actuator train``: compile, split and check, write ``OUT/recipe.yaml``, then run it.
    ``preview`` (``--dry-run --json``, :func:`_cmd_train`): the dry run fills it and prints
    nothing.

    ``compile_train`` writes the data step's split itself (into ``OUT/data``, on ``--dry-run``
    too) after its own refusals, so the recipe is checked exactly as ``run`` will read it: the
    document as written, on the split it names. The run directory is claimed before the first
    write (:func:`_claim`). A refusal before training began removes what ``train`` wrote there,
    so a retry with the same ``--out`` is not refused as taken: one before the run, here; one in
    the run, by :func:`_cmd_run` in this process, which is the training stage's parent and never
    trains, but for one that points at the run's log (``launch.LoggedRefusal``), which keeps it.
    Once training has begun the directory stays. The run is ``_cmd_run`` on the written file, so
    the receipt names that file, and the text ``-v`` prints is its bytes; by default a short
    account (:func:`_plan`) says what was chosen. A dry run prints the recipe and keeps the split
    it names under ``OUT``, so the printed recipe, saved to a file, runs with ``actuator run``
    (``claim_run_dir`` takes a folder that holds no run's record); it writes no recipe file and
    trains nothing.
    """
    from actuator.cli import launch
    from actuator.recipes import memory
    from actuator.recipes.flows import refuse_unresumable, validate_document
    from actuator.recipes.schema import parse_recipe
    from actuator.recipes.train import (
        FULL_FINETUNING_WHY,
        RECIPE_FILENAME,
        compile_train,
        render_recipe,
        settings,
    )

    given, flagged = list(args.data or []), list(args.data_flag or [])
    if given and flagged and given != flagged:
        raise ActuatorRefusal(
            f"The data was given twice, as {' '.join(given)} and as --data "
            f"{' --data '.join(flagged)}; give it one way. Nothing was written."
        )
    args.data = given or flagged  # a list from here on: one DATA, or several to mix
    if not args.data:
        raise ActuatorRefusal(
            f"Name the data to train on: actuator train DATA, where DATA is a {_FILES} file, "
            f"example:tiny-sft (a dataset shipped with Actuator), or a Hub dataset id. Nothing "
            f"was written."
        )
    chosen_out = args.out is None
    out = _default_out(args.data[0]) if chosen_out else Path(args.out)
    if not chosen_out and out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            f"--out {out} already exists and is not an empty directory; train writes a new "
            f"report directory and never writes beside an earlier record. Pass a new --out. "
            f"Nothing was written."
        )
    # The refusals that need no recipe, before anything is read, downloaded or written.
    resumed = named.typed(args).get("training.resume_from_checkpoint")
    try:
        if resumed is not None:
            refuse_unresumable(resumed)
        launch.check_gpus(args.gpus, fsdp_offload=args.fsdp_offload)
    except ActuatorRefusal as exc:
        raise _written(exc) from None
    detail = args.verbose or args.dry_run  # else the short account
    # One process sees one GPU, before compile_train's checks start CUDA here. A run whose vLLM
    # is a server on a card of its own (--vllm-mode server or async) uses a card for the server
    # too; the value is read as typed, because this runs before train writes the recipe.
    one_card = (
        launch.pin_one_card(plain=not detail)
        if args.gpus == 1
        and named.typed(args).get("training.vllm_mode") not in ("server", "async")
        else None
    )
    # A dry run claims the folder too: it writes the split there, where its recipe names it.
    out, created = _claim(out, numbered=chosen_out)
    args.out = str(out)
    if not args.dry_run:
        args.claimed = out  # the run's folder, which Ctrl-C's lines read (`_stopped`)
    path = out / RECIPE_FILENAME
    notices: list[str] = []  # train's warnings, which the short account says before training
    # By default a line says what it does first, which can take minutes (a Hub dataset).
    reading = f"{' and '.join(args.data)} and checking the run (downloading if needed) ..."
    try:
        # The data step and the checks read the data, the model's config and its tokenizer,
        # which a first run downloads: by default what the libraries print meanwhile goes to the
        # run's log (`launch.saying`, `launch.writes_to`). A dry run's stdout is the recipe it
        # prints below, so there it goes to stderr, where the libraries' own logging writes
        # (transformers 5.15.1 `utils/logging.py:91`): a bare print of theirs, such as the
        # docstring check run as a processor's class is defined (`utils/auto_docstring.py:3958`),
        # would otherwise be the recipe's first line.
        with (
            launch.saying(
                None if detail else labelled("Reading", [reading])[0],
                None if detail else out / launch.TRAINING_LOG,
            ),
            contextlib.redirect_stdout(sys.stderr) if args.dry_run else contextlib.nullcontext(),
        ):
            document, comments, local = compile_train(
                args,
                mps_available=_mps_available,
                cuda_levers_unavailable=_cuda_levers_unavailable,
                vllm_unavailable=_vllm_unavailable,
                notices=notices,
            )
            # `local` is the split's train.jsonl, under --out on a dry run too.
            recipe = parse_recipe(
                {**document, "transform": {**document["transform"], "dataset": str(local)}},
                source=str(path),
            )
            # Counting the processes the run will start (GRPO's group rule): WORLD_SIZE is unset
            # here.
            validate_document(recipe, processes=args.gpus)
            _refuse_unavailable(recipe)  # the run's own check of what this machine lacks
            try:  # the launch's own check (--gpus, --fsdp-offload, the vLLM server's GPU)
                cards = launch.check(recipe, args.gpus, fsdp_offload=args.fsdp_offload)
                if preview is not None:
                    # The preview carries every refusal the run gives before its download: the
                    # launch's own memory and whole-load checks, on the same cards.
                    launch.check_before_download(
                        recipe, cards, args.gpus, offload=args.fsdp_offload
                    )
            except ActuatorRefusal as exc:
                raise _written(exc) from None
        # Every detail with -v and on --dry-run, which prints a recipe: comment lines, so a dry
        # run's output stays one. By default the short account below says what is chosen; the
        # preview (--json) says it as data instead.
        if detail and preview is None:
            if chosen_out:
                print(
                    f"# The run directory is {out} (no --out was given; --out DIR chooses one).\n"
                )
            if one_card:
                print(f"# {one_card}\n")
            # Before anything is fetched or run: the config alone. compile_train has
            # already fitted the batch it chose with the same estimate, and the launch
            # checks each GPU's share again; printing it decides nothing, and a failure to print
            # it is shown below and the run proceeds.
            try:
                print(memory.describe(document), end="")
            except Exception as exc:  # noqa: BLE001 - surfaced as the line below, not masked
                reason = " ".join(str(exc).split())
                print(f"# memory estimate unavailable: {type(exc).__name__}: {reason}\n")
        if preview is not None:  # the recipe as `train` writes it, and the command it then runs
            import json

            written_split = json.loads((local.parent / "split.json").read_text(encoding="utf-8"))
            chosen = settings(document, comments)  # the reasons the recipe's comments give
            if getattr(args, "full_finetuning", False):  # a switch; the recipe declares no lora:
                chosen.append({"key": "full_finetuning", "value": True, "why": FULL_FINETUNING_WHY})
            preview.update(
                recipe=render_recipe(document, comments, path=path, written=True, split=True),
                settings=chosen,
                split={k: len(written_split.get(k, ())) for k in ("train", "dev", "unseen")},
                command=shlex.join(
                    ["actuator", "run", str(path), "--out", str(out)]
                    + (["--gpus", str(args.gpus)] if args.gpus != 1 else [])
                    + (["--fsdp-offload"] if args.fsdp_offload else [])
                ),
                out=str(out),
                estimate=_estimate(document),
            )
            return EXIT_OK
        text = render_recipe(document, comments, path=path, written=not args.dry_run, split=True)
        if args.dry_run:  # the split stays where the recipe names it; nothing else is written
            print(text, end="")
            print(
                f"# Nothing was trained; the split is in {local.parent}. Save this recipe as "
                f"recipe.yaml and train it with: actuator run recipe.yaml"
            )
            return EXIT_OK
        try:
            with path.open("x") as stream:  # exclusive create: a recipe is never replaced
                stream.write(text)
        except FileExistsError:
            raise ActuatorRefusal(
                f"{path} appeared while train was writing it. Pass a new --out. Nothing was run."
            ) from None
    except BaseException:
        _discard(out, created=created)
        raise
    if detail:
        print(text, end="")
        print(f"\n  wrote {path}")
    else:
        plan = _plan(recipe, out, " and ".join(args.data), args.gpus, notices)
        for line in [*plan, *labelled("Recipe", [f"{path} (every setting, with the reason for it)"])]:
            print(line)
        if one_card:
            print(one_card)
    return _cmd_run(
        argparse.Namespace(
            recipe=str(path),
            out=args.out,
            new_run_id=None,
            no_cache=False,
            qualify_every=None,
            verbose=args.verbose,
            gpus=args.gpus,
            fsdp_offload=args.fsdp_offload,
            # The run directory train claimed, for the run to remove if it is refused before
            # training began (`_discard_untrained`, in this process: the training stage's parent).
            owned={"dir": str(out), "created": created},
            # train printed the plan, and what to try after a worse result is said in its flags.
            by_train=True,
        )
    )


def _estimate(document: dict[str, Any]) -> dict[str, Any] | None:
    """The preview's memory estimate (``memory.summary``), or ``None`` where it cannot be made,
    with the reason said on stderr, as the dry run's text says it in its place."""
    from actuator.recipes import memory

    try:
        return memory.summary(document)
    except Exception as exc:  # noqa: BLE001 - said below, as the text's line says it, not masked
        reason = " ".join(str(exc).split())
        print(f"# memory estimate unavailable: {type(exc).__name__}: {reason}", file=sys.stderr)
        return None


def _claim(out: Path, *, numbered: bool) -> tuple[Path, bool]:
    """``(the run directory, whether train made it)``, claimed before anything is written: made
    here with an exclusive ``mkdir`` (the claim itself), so two ``train`` runs started together
    cannot take one directory and delete each other's split. The default name gets
    ``-2``, ``-3`` … when another run took it in the same second; a given ``--out`` that already
    exists is an empty directory (refused otherwise, above), used as it is."""
    if not numbered and out.exists():
        return out, False
    candidate, number = out, 1
    while True:
        try:
            candidate.mkdir(parents=True)
            return candidate, True
        except FileExistsError:
            if not numbered:
                raise ActuatorRefusal(
                    f"--out {out} appeared while train was starting. Pass a new --out. Nothing "
                    f"was written."
                ) from None
            number += 1
            candidate = out.with_name(f"{out.name}-{number}")


def _discard(out: Path, *, created: bool) -> None:
    """Remove what ``train`` and a refused run wrote under ``out`` (the split, the recipe, the
    reference it measured): ``out`` itself when ``train`` created it, else the contents of the
    empty directory it was given."""
    if created:
        shutil.rmtree(out, ignore_errors=True)
        return
    for child in out.iterdir() if out.is_dir() else ():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


def _default_out(data: str) -> Path:
    """``runs/<data name>-<YYYYMMDD-HHMMSS>`` in the working directory: a new directory for
    each run, named for what it trained on."""
    name = re.sub(r"[^\w.-]+", "-", Path(data.removeprefix(EXAMPLE).rstrip("/")).stem) or "data"
    return Path("runs") / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"


_CHECKPOINT = re.compile(r"^checkpoint-(\d+)$")
"""transformers' checkpoint folder name (``PREFIX_CHECKPOINT_DIR``, ``trainer_utils.py:266-267``,
5.15.0): ``checkpoint-<global step>``."""


def _last_checkpoint(folder: Path) -> Path | None:
    """The whole checkpoint (``flows.whole_checkpoint``) of the highest step in ``folder``, or
    ``None``: transformers' ``get_last_checkpoint`` (``trainer_utils.py:270-279``, 5.15.0), which
    takes the highest, whole or not, restated because ``actuator/cli`` may not import
    transformers."""
    from actuator.recipes.flows import whole_checkpoint

    found = [
        (int(match.group(1)), child)
        for child in (folder.iterdir() if folder.is_dir() else ())
        if (match := _CHECKPOINT.match(child.name)) and child.is_dir()
    ]
    whole = (child for _, child in sorted(found, reverse=True) if whole_checkpoint(child))
    return next(whole, None)


def _processes_of(checkpoint: Path) -> int:
    """How many processes wrote ``checkpoint``: transformers saves one ``rng_state_<rank>.pth``
    per process under a launch of several, and ``rng_state.pth`` alone otherwise
    (``Trainer._save_rng_state``, ``trainer.py:3232-3235``, 5.15.0)."""
    return len(list(checkpoint.glob("rng_state_*.pth"))) or 1


def _cmd_resume(args: Any) -> int:
    """``actuator resume RUN``: RUN's recipe as it ran (``RUN/recipe.yaml``, which names RUN's
    own split), with ``training.resume_from_checkpoint`` set to RUN's last checkpoint, written
    into a new run directory and run there as ``train`` runs its recipe (RUN is read, never
    written, so its record stays a closed branch of the report tree). The trainer resumes from
    the checkpoint's model, optimizer, schedule, random state and step (transformers'
    ``Trainer.train(resume_from_checkpoint=...)``), so the run trains the steps RUN had left.
    By default on as many GPUs as wrote the checkpoint. It prints one line saying so, then the
    short account ``actuator run`` prints; ``-v`` prints the recipe it wrote and every detail of
    the run instead."""
    import yaml

    from actuator.cli import launch
    from actuator.recipes.train import RECIPE_FILENAME

    run = Path(args.run)
    written = run / RECIPE_FILENAME
    if not written.is_file():
        last = _last_checkpoint(run / launch.CHECKPOINTS_DIR)
        own = (  # said only where the folder holds a checkpoint to name
            ""
            if last is None
            else f" For a recipe of your own: {_resume_by_recipe('your recipe', last.resolve())}."
        )
        raise ActuatorRefusal(
            f"{run} holds no {RECIPE_FILENAME}, so there is no recipe to resume: resume reads "
            f"the recipe `actuator train` writes into its run directory.{own} Nothing was run."
        )
    if (run / "receipt.json").is_file():
        raise ActuatorRefusal(
            f"The run in {run} finished (its receipt is written), so there is nothing to "
            f"resume: `actuator explain {run} --plain` says how it did. To train longer, train "
            f"again with more steps (--steps N). Nothing was run."
        )
    saved = run / launch.CHECKPOINTS_DIR
    checkpoint = _last_checkpoint(saved)
    if checkpoint is None:
        raise ActuatorRefusal(
            f"{run} holds no checkpoint to resume from (none in {saved} was written in full). A "
            f"run saves one every training.save_steps steps (--save-steps N); one that stopped "
            f"before its first was written starts over: train it again. Nothing was run."
        )
    gpus = _processes_of(checkpoint) if args.gpus is None else args.gpus
    launch.check_gpus(gpus, fsdp_offload=args.fsdp_offload)
    document = yaml.safe_load(written.read_text(encoding="utf-8"))
    # The recipe the account's `Try` line names to change for another try: RUN's, which trains
    # from the start unless RUN itself resumed. A resume takes its learning rate and schedule
    # from the checkpoint (transformers' `Trainer._load_optimizer_and_scheduler`), so the
    # resumed recipe written below is not the one to change.
    again = f"{written}" + (
        ", with its training.resume_from_checkpoint removed"
        if (document.get("training") or {}).get("resume_from_checkpoint")
        else ""
    )
    document["training"] = {
        **(document.get("training") or {}),
        "resume_from_checkpoint": str(checkpoint.resolve()),
    }
    chosen = args.out is None
    out = run.with_name(f"{run.name}-resumed") if chosen else Path(args.out)
    if not chosen and out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            f"--out {out} already exists and is not an empty directory; resume writes a new run "
            f"directory and never writes beside an earlier record. Pass a new --out. Nothing "
            f"was written."
        )
    out, created = _claim(out, numbered=chosen)
    args.claimed = out  # the run's folder, which Ctrl-C's lines read (`_stopped`)
    path = out / RECIPE_FILENAME
    text = (
        f"# Resumed from {checkpoint.resolve()}: the recipe {written.resolve()} ran, with "
        f"training.resume_from_checkpoint\n# set to that checkpoint. Its comments say why each "
        f"value was chosen. {run.resolve()} is left as it was.\n"
        + yaml.safe_dump(document, sort_keys=False)
    )
    try:
        with path.open("x", encoding="utf-8") as stream:  # a recipe is never replaced
            stream.write(text)
    except BaseException:
        _discard(out, created=created)
        raise
    step = checkpoint.name.split("-")[-1]
    if args.verbose:
        print(text, end="")
        print(f"\n  wrote {path}, resuming from step {step} on {gpus} GPU{'s' if gpus > 1 else ''}")
    else:  # the short account `actuator run` prints follows
        print(labelled("Resuming", [f"{run} from step {step}; {run} is left as it was"])[0])
    return _cmd_run(
        argparse.Namespace(
            recipe=str(path),
            out=str(out),
            new_run_id=None,
            no_cache=False,
            qualify_every=None,
            verbose=args.verbose,
            gpus=gpus,
            fsdp_offload=args.fsdp_offload,
            owned={"dir": str(out), "created": created},  # removed if refused before training
            again=again,  # the recipe the account says to change, after a worse result
        )
    )


def _unsloth_unavailable() -> str | None:
    """Why this machine cannot run the unsloth engine, or ``None``: the unsloth adapter's own
    answer (``actuator/cli`` may not import torch), which needs the trl extra to be asked."""
    import importlib.util

    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        return "the trl extra is not installed here: pip install 'actuator[trl,unsloth]'"
    from actuator.adapters.trl.unsloth import unsloth_unavailable

    return unsloth_unavailable()


def _vllm_unavailable() -> str | None:
    """Why this machine cannot generate with vLLM, or ``None``: the RL adapter's own answer,
    asked as :func:`_unsloth_unavailable` asks its own."""
    import importlib.util

    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        return "the trl extra is not installed here: pip install 'actuator[trl,vllm]'"
    from actuator.adapters.trl.methods import vllm_unavailable

    return vllm_unavailable()


def _mps_available() -> bool | None:
    """Whether torch can use this Mac's GPU; ``None`` when torch is not installed (a base
    install's dry run). Asked through the inference adapter: ``actuator/cli`` may not
    import torch (``tests/test_import_purity.py``)."""
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return None
    from actuator.adapters.inference.chat import mps_available

    return mps_available()


def _refuse_unavailable(recipe: Any) -> None:
    """What this machine lacks for the recipe, as the run asks it before it measures anything:
    the mlx engine's own check (``mlx_unavailable(recipe)``, a machine check that belongs to
    the run, not to document validation) and the appliance's ``refuse_unavailable``
    (a device, an engine, a lever's component, a teacher's vocabulary), so ``train`` refuses
    before it writes its recipe or trains. Asked through the adapters (``actuator/cli`` may not
    import torch); without the trl extra nothing here can run a TRL recipe, and a dry run still
    prints it. The refusal keeps the adapter's text, after the named recipes or typed flags
    that set its keys, and ends as this path does: nothing was written (``train`` removes what
    it wrote)."""
    import importlib.util

    try:
        if recipe.trainer_settings.engine == "mlx":
            from actuator.adapters.mlx import mlx_unavailable

            problem = mlx_unavailable(recipe)
            if problem is not None:
                raise ActuatorRefusal(problem)
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
            return
        from actuator.adapters.trl.appliance import refuse_unavailable

        refuse_unavailable(recipe)
    except ActuatorRefusal as exc:
        text, record = str(exc), recipe.named_recipes
        names, typed = ((), {}) if record is None else (record.names, record.overrides)
        sources = [f"named recipe {name} (--{name})" for name in names
                   if any(key in text for key in named.read(name))]
        sources += [named.flag(key) for key in typed if key in text]
        verb = "sets" if len(sources) == 1 else "set"
        prefix = f"{' and '.join(sources)} {verb} what follows: " if sources else ""
        raise _written(exc, prefix) from None


def _written(exc: ActuatorRefusal, prefix: str = "") -> ActuatorRefusal:
    """A launch's or an adapter's refusal as ``train`` ends it, before it has run anything:
    ``prefix`` first, and "Nothing was written." in place of "Nothing was run."; its code, facts
    and remedies kept (``errors.refusal_record``)."""
    return ActuatorRefusal(
        prefix + str(exc).replace("Nothing was run.", "Nothing was written."),
        code=exc.code,
        facts=exc.facts,
        remedies=exc.remedies,
    )


def _cuda_levers_unavailable(
    *, liger: bool, bitsandbytes: bool, model: str, padding_free: bool = False, **shared: Any
) -> str | None:
    """Why the flags' CUDA levers cannot run here, or ``None``. Answered by the TRL
    adapter (``actuator/cli`` may not import torch), so without the trl extra, which every
    CUDA lever needs, that is the answer. ``shared`` (a typed ``model_args``'
    ``trust_remote_code``) goes on to the model's config read."""
    import importlib.util

    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        return "the trl extra is not installed here: pip install 'actuator[trl,cuda]'"
    from actuator.adapters.trl.appliance import cuda_levers_unavailable

    return cuda_levers_unavailable(
        liger=liger, bitsandbytes=bitsandbytes, model=model, padding_free=padding_free, **shared
    )


def _cmd_run(args: Any) -> int:
    if getattr(args, "live", False):
        from actuator.cli.live import run_live
        from actuator.recipes.schema import load_recipe

        report = Path(args.out or load_recipe(args.recipe).report) / (args.new_run_id or "")
        code = run_live(args.argv, report)
        if code == -signal.SIGINT:  # Ctrl-C: the run said what it kept (its output is above)
            raise _RunStopped
        if code == EXIT_REFUSED:  # this command ends as the run did: by its refusal, if it wrote one
            relay_refusal()
        # A run ended by a signal has no verdict: the contract's 3, not a negative code.
        return code if code >= 0 else EXIT_CRASH
    from actuator.cli import launch
    from actuator.recipes.schema import load_recipe

    # In the parent, the run's processes (--gpus), so a hand-written budget.epochs compiles to the
    # steps its ranks train, and the receipt's budget and digest are those; in a training stage,
    # None: the launch's own WORLD_SIZE, as the ranks count it.
    processes = None if launch.inside_launch() else (getattr(args, "gpus", None) or 1)
    recipe = load_recipe(args.recipe, processes=processes)
    owned = getattr(args, "owned", None)  # train's claim (`_cmd_train`); None for `actuator run`
    # The short account, from the process that launches (the launch prints a line as each step
    # begins and the progress, `launch.relaunch`); -v prints every detail instead. A refusal and
    # a crash print themselves.
    plain = not (getattr(args, "verbose", False) or launch.inside_launch())
    by_train = bool(getattr(args, "by_train", False))
    run_dir = launch.report_dir(args, recipe)
    if plain and not by_train:  # train printed its own, with the data as you named it
        for line in _plan(recipe, run_dir, None, getattr(args, "gpus", None) or 1):
            print(line)
    # Ctrl-C reaches `main`, which says what the run kept (`_stopped`).
    with launch.stops_on_sigterm():  # a SIGTERM stops this run's children too
        try:
            code = _run(args, recipe)
        except BaseException as exc:
            # A refusal that points at the run's log keeps the folder the log is in.
            if (
                owned is not None
                and not isinstance(exc, launch.LoggedRefusal)
                and (isinstance(exc, ActuatorRefusal) or plain_error(exc))
            ):
                _discard_untrained(owned, run_dir)
            raise
    if code == EXIT_REFUSED:
        # The training stage's refusal, which the launch printed and this command ends by, is
        # this command's record; a blocked gate's 2 finds none, as the stage wrote none.
        relay_refusal()
    if owned is not None and code == EXIT_REFUSED:
        _discard_untrained(owned, run_dir)
    if plain:
        from actuator.audit.receipt import RECEIPT_FILENAME, read_receipt

        if (run_dir / RECEIPT_FILENAME).is_file():  # it trained to a verdict
            account = render_account(
                read_receipt(run_dir),
                run_dir,
                typed_flags=by_train,
                recipe=getattr(args, "again", None),  # `resume`'s: the user named no recipe
            )
            for line in account:
                print(line)
    return code


def _plan(
    recipe: Any, folder: Path, data: str | None, gpus: int, notes: Sequence[str] = ()
) -> list[str]:
    """The opening of the short account (``_render.render_plan``): the data as you named it
    (``train``'s DATA), else the source the data step recorded, else the recipe's dataset; where
    it trains, from the recipe's engine and device and this computer's GPUs
    (``hardware.detect``), with the GPU vLLM's server takes (``launch._serves``); and ``notes``,
    ``train``'s warnings (``compile_train``'s ``notices``)."""
    import json

    from actuator.recipes import hardware

    dataset, settings = recipe.transform.dataset, recipe.trainer_settings
    split = None
    if dataset and rows.split_parts(dataset) is not None:  # a split the data step wrote
        record = Path(dataset).expanduser().parent / "split.json"
        split = json.loads(record.read_text(encoding="utf-8"))
    if settings.engine == "mlx" or settings.device == "mps":
        where = "this Mac"
    elif settings.device == "cpu" or hardware.detect().kind != "cuda":
        where = "this computer's processor (CPU)"
    else:
        from actuator.cli import launch

        where = "an NVIDIA GPU" if gpus == 1 else f"{gpus} NVIDIA GPUs"
        if launch._serves(recipe):  # a GPU of its own for the server (vllm_mode server or async)
            where += ", and another for vLLM's server"
    name = data or (split["source"]["path"] if split else str(dataset))
    return render_plan(recipe, folder=folder, data=name, split=split, where=where, notes=notes)


def _run(args: Any, recipe: Any) -> int:
    """The run in this process's part of it: the parent of the training stage
    (``launch.relaunch``, which never trains), or the training stage a launcher started
    (``launch.inside_launch``), which runs ``flows.run_recipe`` here. The progress is the
    launching process's (``launch.relaunch``)."""
    from actuator.cli import launch

    if not launch.inside_launch():
        return launch.relaunch(args, recipe)  # every engine, every --gpus, the vLLM server
    # Imported here, not at module scope: `validate` and `explain` must reach a
    # verdict on a machine with no trainer stack, and a top-level import of the
    # flows would pull torch into every invocation of every command.
    from actuator.recipes.flows import run_recipe

    return run_recipe(args)


def _discard_untrained(owned: dict[str, Any], run_dir: Path) -> None:
    """``train``'s run directory removed after a refusal, when training never began: none of
    a run's record is in it (``flows.RUN_ARTIFACTS``, the files ``claim_run_dir`` reads as a run;
    the progress rows from the first logged step, the audit log, the receipt of a blocked gate).
    Such a run produced nothing to keep (its ``launch.TRAINING_LOG`` goes with it), so the same
    ``--out`` works on the retry; a run that trained keeps its directory (a diverged run's rows, a
    blocked gate's receipt). :func:`_cmd_run` does not call this for a refusal that points at that
    log (``launch.LoggedRefusal``)."""
    from actuator.recipes.flows import RUN_ARTIFACTS

    if not any((run_dir / name).exists() for name in RUN_ARTIFACTS):
        _discard(Path(owned["dir"]), created=bool(owned["created"]))


def _cmd_watch(args: Any) -> int:
    """``actuator watch``: follow a run's audit log until the run ends, then, once the
    receipt holds the gate's verdict, what ``explain --plain`` says and its exit; a run that a
    refusal ended (``flows.REFUSED_FILE``, which it writes in place of a receipt) ends the follow
    too, with the refusal's sentence and the run's own exit, 2."""
    from actuator.audit.narrate import AUDIT_FILENAME
    from actuator.cli.live import watch
    from actuator.recipes.flows import REFUSED_FILE

    report = Path(args.report)
    if not report.is_dir():
        raise ActuatorRefusal(
            f"{report} is not a directory. `actuator watch` follows the report directory "
            f"a run writes its audit log into: the --out given to `actuator run`, or the "
            f"recipe's `report:`."
        )
    receipt, refused = report / "receipt.json", report / REFUSED_FILE
    # A run with control omitted writes no audit log, so its end is its receipt, or its refusal.
    watch(
        report / AUDIT_FILENAME,
        out=sys.stdout,
        tty=sys.stdout.isatty(),
        done=lambda: receipt.is_file() or refused.is_file(),
    )
    if receipt.is_file():
        return _cmd_explain(argparse.Namespace(run_dir=str(report), as_plain=True))
    if refused.is_file():
        print(f"The run was refused and ended with no receipt ({refused}):")
        for line in render_refusal(ActuatorRefusal(refused.read_text(encoding="utf-8").strip())):
            print(line)
        return EXIT_REFUSED
    print(
        f"The gate is decided after training, when the receipt is written: "
        f"actuator explain {report} --plain"
    )
    return EXIT_OK


def _cmd_stop(args: Any) -> int:
    """``actuator stop RUN``: ask the training in RUN to stop and keep its model; it looks for the
    request every second and stops when the step under way then ends (``launch.request_stop``,
    which the web app's Stop and keep calls too)."""
    from actuator.cli import launch

    stop = launch.request_stop(args.run)
    print(
        f"Asked the run in {args.run} to stop ({stop}): it looks for this every second and ends "
        f"training when the step under way then ends, saves the model and judges it as a finished "
        f"run is judged. When it ends: actuator explain {args.run} --plain"
    )
    return EXIT_OK


_DOCTOR_PACKAGES = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "accelerate",
    "datasets",
    "huggingface_hub",
    "bitsandbytes",
    "liger-kernel",
    "vllm",
    "unsloth",
    "torchao",
    "mlx",
    "mlx-lm",
    "mlx-lm-lora",
    "lm-eval",
    "mergekit",
    "markitdown",
    "trackio",
)
"""The libraries ``trl env`` reports (trl 1.14.2 ``scripts/env.py:59-75``), and those of
Actuator's extras."""


def _doctor() -> dict[str, Any]:
    """What ``actuator doctor`` reports, as one JSON-able object: TRL's ``trl env`` report
    (``scripts/env.py``, trl 1.14.2: platform, Python, each library's version, the accelerators),
    read without importing the libraries (``importlib.metadata``), and Actuator's own facts: the
    GPUs ``recipes.hardware.detect`` reads, whether this computer can run each engine
    ``training.engine`` takes (``actuator``, ``trl``, ``unsloth``, ``mlx``) and vLLM, and what each
    needs that is missing here (the adapters' own checks), the tools beside the install
    (llama.cpp's, where ``actuator export`` looks; the opt-in environments beside it), the
    Hugging Face cache, token and offline mode, free disk space, and each listed model's fit on
    this computer and whether it is downloaded (``hardware.fits``). For the web app's first
    screen, beside those and never in their place: ``schema``; ``os``; each GPU's ``name``;
    ``host_memory_gib``, this computer's memory; ``disk_free_gib``, ``{"root", "hf_home"}``;
    ``tools.gguf``, ``None`` where
    ``actuator export --gguf`` has its tools, else why not; ``hub``, signed in (a token saved)
    and offline; ``default_model``, what ``train`` trains with no ``--model``
    (``hardware.default_model``); and ``home``, the folder the CLI and the app keep runs in."""
    import importlib.metadata
    import importlib.util
    import platform

    from actuator.actuators.quantize import INSTALLER
    from actuator.adapters.mlx import mlx_unavailable  # imports no mlx: a check of this machine
    from actuator.recipes import hardware

    def version(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    def disk(path: Path) -> dict[str, Any]:
        where = path.expanduser()
        while not where.exists() and where != where.parent:  # the disk it would be made on
            where = where.parent
        usage = shutil.disk_usage(where)
        return {
            "path": str(path),
            "free_gib": round(usage.free / 2**30, 1),
            "total_gib": round(usage.total / 2**30, 1),
        }

    machine = hardware.detect()
    trl_missing = (
        None
        if importlib.util.find_spec("torch") and importlib.util.find_spec("trl")
        else "the trl extra is not installed here: pip install 'actuator[trl]'"
    )
    beside = Path(sys.prefix)  # the install's environment directory (`actuator export`)
    hub: dict[str, Any] = {"installed": importlib.util.find_spec("huggingface_hub") is not None}
    places = [hardware.home(), Path.cwd()]
    if hub["installed"]:
        from huggingface_hub import constants, get_token

        hub.update(
            token_saved=get_token() is not None,
            cache=str(constants.HF_HUB_CACHE),
            offline=bool(constants.HF_HUB_OFFLINE),
        )
        places.append(Path(constants.HF_HUB_CACHE))
    names = _gpu_names() if machine.kind == "cuda" else {}
    # What `actuator export --gguf` runs (actuators/quantize.py): the converter, and
    # llama-quantize for every type but f16 and bf16, where the installer puts them.
    tools = beside / "llama.cpp"
    missing = [
        f"llama.cpp's {what} (looked for {path})"
        for what, path in (
            ("GGUF converter", tools / "convert" / "convert_hf_to_gguf.py"),
            ("llama-quantize", tools / "bin" / "llama-quantize"),
        )
        if not path.is_file()
    ]
    gguf = (
        f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not installed beside "
        f"this Actuator. {INSTALLER}."
        if missing
        else None
    )
    entry, why = hardware.default_model(machine)
    host = hardware.host_memory()
    return {
        "schema": "actuator.doctor/v1",
        "actuator": version("actuator"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "device": machine.kind,
        "gpus": [
            {"id": card, "name": names.get(card), "memory_gib": gib}
            for card, gib in zip(machine.gpu_ids, machine.card_memory_gib, strict=True)
        ],
        "memory_gib": list(machine.gpu_memory_gib),
        # This computer's memory (an Apple Silicon Mac's unified memory), beside memory_gib's
        # GPU list; None where the system does not report it.
        "host_memory_gib": None if host is None else round(host / 2**30, 1),
        "packages": {name: version(name) for name in _DOCTOR_PACKAGES},
        # Every engine training.engine takes, then vLLM's generation. None: ready here; else
        # what it needs, in the adapter's words. The actuator engine is TRL's trainer with its
        # fast path, each part running where it applies, so it trains wherever trl does.
        "engines": {
            "actuator": trl_missing,
            "trl": trl_missing,
            "unsloth": _unsloth_unavailable(),
            "mlx": mlx_unavailable(),
            "vllm": _vllm_unavailable(),
        },
        "tools": {
            "llama.cpp": str(beside / "llama.cpp") if (beside / "llama.cpp").is_dir() else None,
            "ollama": shutil.which("ollama"),
            "llm-compressor": (
                str(beside / "llm-compressor") if (beside / "llm-compressor").is_dir() else None
            ),
            "heretic": str(beside / "heretic") if (beside / "heretic").is_dir() else None,
            "gguf": gguf,
        },
        "hugging_face": hub,
        # None, not False, where huggingface_hub is not installed to ask.
        "hub": {"signed_in": hub.get("token_saved"), "offline": hub.get("offline")},
        "telemetry": {"DO_NOT_TRACK": os.environ.get("DO_NOT_TRACK")},
        "disk": [disk(place) for place in places],
        # Beside disk's list, by role: the free space where runs are kept (`home`, the app's
        # default root) and where Hugging Face downloads land (its hub cache, under HF_HOME unless
        # HF_HUB_CACHE moves it; None where huggingface_hub is not installed).
        "disk_free_gib": {
            "root": disk(hardware.home())["free_gib"],
            "hf_home": disk(Path(hub["cache"]))["free_gib"] if hub["installed"] else None,
        },
        "models": hardware.fits(machine),
        "default_model": {
            "id": entry["id"] if entry else None,
            "revision": entry["revision"] if entry else None,
            "reason": why,
        },
        "home": str(hardware.home()),
    }


def _gpu_names() -> dict[str, str]:
    """Each NVIDIA GPU's name by its id, the ``GPU-`` UUID ``recipes.hardware.detect`` lists
    (nvidia-smi's ``--query-gpu``, as ``detect`` asks it, with ``name``); a ``MIG-`` slice's id is
    not among them. Empty where the driver does not answer."""
    import subprocess

    try:
        listed = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    return dict(line.split(", ", 1) for line in listed.splitlines() if ", " in line)


_FIT_WORDS = {
    "fits": "fits",
    "fits_low_memory": "fits with --low-memory",
    "too_big": "too big for this computer",
    "not_checked": "fit not checked",
}
"""``hardware.fits``' four fit words as ``doctor`` says them, after the page's
(``ui/static/strings.js``), with ``train``'s flag where the page names its switch."""


def _cmd_doctor(args: Any) -> int:
    """``actuator doctor [--json]``: :func:`_doctor`'s report, as JSON or as the ``- key: value``
    lines ``trl env`` prints for pasting into an issue."""
    import json

    report = _doctor()
    if args.as_json:
        print(json.dumps(report, indent=2))
        return EXIT_OK

    def shown(value: Any) -> str:
        return "none" if value is None else str(value)

    print("Copy-paste the following information when reporting an issue:\n")
    for key in ("actuator", "python", "platform", "device"):
        print(f"- {key}: {shown(report[key])}")
    for card in report["gpus"]:
        print(f"- GPU {card['id']}: {shown(card['memory_gib'])} GiB")
    for section in ("packages", "engines", "tools", "hugging_face", "telemetry"):
        print(f"- {section.replace('_', ' ')}:")
        for name, value in report[section].items():
            if section == "packages":
                value = value or "not installed"
            elif section == "engines":
                value = value or "ready"
            elif section == "tools":  # gguf names why its tools are not ready; the rest a path
                value = value or ("ready" if name == "gguf" else "not found")
            elif section == "hugging_face":  # the report's own keys (token_saved), said in words
                name = name.replace("_", " ")
            print(f"  - {name}: {shown(value)}")
    print("- disk:")
    for place in report["disk"]:
        print(f"  - {place['path']}: {place['free_gib']} GiB free of {place['total_gib']} GiB")
    print("- models for this computer:")
    for entry in report["models"]:
        peak = entry.get("peak_gib")
        about = f", about {peak:.1f} GiB" if isinstance(peak, (int, float)) else ""
        if about and entry["fit"] == "fits_low_memory":  # its peak is the one without the flag
            about += " without it"
        if entry["downloaded"]:
            here = "downloaded"
        elif report["hugging_face"]["installed"]:
            here = "not downloaded"
        else:  # `downloaded` is false where huggingface_hub, the cache's reader, is not installed
            here = "whether it is downloaded is not known"
        fit = _FIT_WORDS[entry["fit"]]
        print(f"  - {entry['id']}: {fit}{about}, {here} ({entry['reason']})")
    return EXIT_OK


def _cmd_explain(args: Any) -> int:
    """``actuator explain``: one read and one verification per document family, its
    exit decided from the document, then the rendering the flags ask for.

    The exit contract is the same for every rendering, deliberately: a pipeline that
    switched to ``--json`` or ``--plain`` must not read a blocked gate or a tampered
    record as success. Integrity outranks every verdict (exit 2). A run that a refusal ended
    (``flows.REFUSED_FILE``, which it writes in place of a receipt) is refused in every
    rendering with that refusal, as ``watch`` and ``stop`` say it."""
    as_json, as_md, as_plain = (
        bool(getattr(args, flag, False)) for flag in ("as_json", "as_md", "as_plain")
    )
    if as_json + as_md + as_plain > 1:
        one = "--json, --md and --plain are renderings of one explanation; pick one."
        print(f"error: {one}", file=sys.stderr)
        _record(ActuatorRefusal(one))
        return EXIT_REFUSED
    from actuator.audit import narrate

    run_dir = Path(args.run_dir)
    has_receipt = (run_dir / "receipt.json").is_file()
    where_json = "integrity_problems in the emitted document"
    if not has_receipt and (run_dir / "qualification.json").is_file():
        # A workflow report directory: --md shares the text rendering.
        from actuator.recipes.workflow import explain_workflow_dir, render_workflow_plain

        lines, document = explain_workflow_dir(run_dir)
        subject, code = "the workflow", _workflow_exit(document)
        payload, plainly = document, render_workflow_plain
    elif not has_receipt and (run_dir / "search.json").is_file():
        # A search directory: the search package owns its document and its exit.
        from actuator.search.document import explain_search_dir, render_search_plain

        lines, document = explain_search_dir(run_dir)
        subject, code = "the search", search_cli.exit_code(document)
        payload, plainly = document, render_search_plain
    else:
        from actuator.audit.receipt import read_receipt, render_receipt, verify_receipt

        subject = "the run"
        if not has_receipt:
            from actuator.recipes.flows import REFUSED_FILE

            refused = run_dir / REFUSED_FILE
            if refused.is_file():
                raise ActuatorRefusal(
                    f"The run was refused and ended with no receipt ({refused}): "
                    f"{refused.read_text(encoding='utf-8').strip()}"
                )
        if as_json or as_md:
            # The brief, which verifies the record as it compiles; its
            # problems are the verifier's, so nothing is hashed twice.
            brief = narrate.compile_brief(args.run_dir)
            document = read_receipt(args.run_dir)
            problems = [*brief.evidence, *dict(brief.audit_chain).get("problems", ())]
            payload, lines = brief.as_dict(), narrate.render_brief_md(brief)
            where_json = "'evidence' and 'audit_chain' in the emitted document"
        else:
            document = read_receipt(args.run_dir)
            checked, problems = verify_receipt(args.run_dir, document)
            lines = render_receipt(document, verbose=getattr(args, "verbose", False)) + checked
        document["integrity_problems"] = problems
        code = EXIT_BLOCKED if dict(document.get("ship_gate") or {}).get("blocks_export") else EXIT_OK
        plainly = narrate.render_receipt_plain
    if as_plain or as_json:  # the plain register only where it is shown
        warning = [narrate.PLAIN_UNVERIFIED] if document.get("integrity_problems") else []
        plain = [*warning, *plainly(document)]
    if as_plain:
        print("\n".join(plain))
        where = "the warning above"
    elif as_json:
        import json

        print(json.dumps({**payload, "plain": plain}, indent=2, sort_keys=True))
        where = where_json
    else:
        print("\n".join(lines))
        where = (
            "the Evidence integrity section above"
            if as_md and subject == "the run"
            else "the MISMATCH lines above"
        )
    if document.get("integrity_problems"):
        refusal = _integrity_refusal(subject, where)
        print(refusal, file=sys.stderr)
        _record(ActuatorRefusal(refusal))
        return EXIT_REFUSED
    return code


def _integrity_refusal(subject: str, where: str) -> str:
    """One integrity-failure message for every ``explain`` surface: condition,
    rule, next step."""
    return (
        f"error: {subject}'s integrity check failed (see {where}): the record, or a "
        f"file it points at, does not match the digest recorded for it or has none to "
        f"check, so its verdict is not evidence of anything: do not treat its verdict "
        f"as true or consume its artifact; restore the original files if they were "
        f"changed, or run again into a new directory."
    )


def _cmd_init(args: Any) -> int:
    """``actuator init <kind> <name>`` — write a pip-installable pack."""
    from actuator.packs.scaffold import scaffold

    report = scaffold(args.kind, args.name, dest=args.dest)
    print(f"  scaffolded {report.kind} {report.name!r} in {report.root}")
    for path in report.files:
        print(f"    {path}")
    print("\n  next:")
    for step in report.next_steps:
        print(f"    {step}")
    return EXIT_OK


def _cmd_packs(args: Any) -> int:
    """``actuator packs list`` — the registry, with every refusal shown.

    Exit 2 when any installed pack is refused. A listing that printed a refusal and
    exited 0 would make "this pack does not work" and "this pack works" the same
    event to anything scripting against it — and the refusals here are the point:
    a manifest claiming a capability this build cannot verify does not get to be a
    warning.
    """
    from actuator.packs.discovery import ENTRY_POINT_GROUP, installed_packs

    packs = installed_packs(verify=True)
    print(f"  installed packs (entry-point group {ENTRY_POINT_GROUP!r})")
    if not packs:
        print("    none")
    refused = 0
    for pack in packs:
        manifest = pack.manifest
        name = manifest.name if manifest else "<unreadable>"
        version = manifest.version if manifest else "-"
        print(f"\n    {name}  {version}   <- {pack.source}")
        if manifest is not None:
            print(f"      {manifest.summary}")
            for kind in manifest.kinds:
                print(f"      provides {kind}: {list(manifest.names(kind))}")
            if manifest.requires_actuator:
                print(f"      requires actuator {manifest.requires_actuator}")
            if manifest.homepage:
                print(f"      homepage {manifest.homepage}")
        if pack.refusal:
            refused += 1
            print(f"      REFUSED: {pack.refusal}")
        for problem in pack.problems:
            refused += 1
            print(f"      REFUSED (artifact): {problem}")
        if pack.accepted:
            print("      status: registered")
    if refused:
        sentence = (
            f"{refused} refusal(s). A refused pack contributes NO capability: "
            f"its probe packs are not loadable and its presets are not resolvable. "
            f"Fix the manifest or uninstall the distribution."
        )
        print(f"\n  {sentence}", file=sys.stderr)
        _record(ActuatorRefusal(sentence))
        return EXIT_REFUSED
    return EXIT_OK
