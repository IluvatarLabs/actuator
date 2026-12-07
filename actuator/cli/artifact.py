"""``actuator export`` and ``actuator push``: put a trained model where it runs, or share it.
Their parsers live here, with their handlers, so the command's owner owns both:
``cli/_main.py`` calls :func:`add_export_arguments` and :func:`add_push_arguments`.

Both are thin over :mod:`actuator.actuators.quantize` and :mod:`actuator.actuators.hub`.
``export`` writes exactly one format into ``--out``:

* ``--gguf [--quant T1,T2,...] [--imatrix] [--ollama NAME [--replace]]``: llama.cpp's converter
  once, then ``llama-quantize`` for each type (``q4_k_m`` by default), an Ollama ``Modelfile``
  beside each file (with a run's system prompt), and ``ollama create`` with ``--ollama``; a NAME
  Ollama already has is refused, before converting and again before ``ollama create``, unless
  ``--replace`` is given (``ollama create`` replaces a model without a word).
  llama.cpp's tools are fetched at the pinned release the first time an export needs them
  (``actuators/_gguf_tools``; ``scripts/install.sh`` and the app's Training Engine add-on place
  them the same way); ``--converter`` names another converter.
* ``--merged``: the model as one standalone Hugging Face checkpoint (a LoRA adapter merged onto
  its original, in its run's declared ``training.dtype``, else the original's own precision, as
  a run on a graphics card loads it; a whole model copied as it is).
* ``--torchao [SCHEME]`` (``training.qat_scheme``'s names; a QAT run's own scheme when none is
  given), ``--vllm SCHEME`` (llm-compressor, in its own environment) and
  ``--mlx [--q-bits 4|8]``: a quantized checkpoint directory at ``--out``.
* ``--adapter``: the LoRA adapter a run kept, unmerged, at ``--out``.

A LoRA adapter (a default run's ``export-adapter``, the adapter it kept alone as its model, or any
other) is merged onto the model it started from (``quantize.merged``) before every format but
``--adapter``.

A run whose gate blocked its export keeps the weights its final measurement scored in
``export-native.scoring`` (``flows.SCORED_EXPORT``), and its adapter; ``export`` takes that folder
only with ``--export-anyway``, once the user has the verdict, and then writes it in any of the
formats above, saying in its account and in ``blocked-export.json`` beside the files that the gate
blocked it (:data:`BLOCKED_RECORD`). Every other model inside such a run (its adapter, a
checkpoint) is held the same way (``quantize.held_back_by``). The run's receipt, written when the
run ended, is not rewritten.

ARTIFACT is a model directory, or a run's folder, which stands for the model it kept
(``quantize.kept_model``). When it is a run's ``export-adapter`` or ``export-native``, its parent
is the run: the run's own training rows calibrate ``--imatrix`` and a static ``--vllm`` scheme, its
adapter is what ``--adapter`` copies, and each quantized GGUF file is judged against the 16-bit
file it was quantized from, on the run's unseen rows (``actuator.eval.quantized.judge_export``,
into ``<out>/quantized.json``; ``--no-judge`` skips it).

The installed converter runs under this install's own interpreter, as Unsloth's and Axolotl's
exports run it, so the transformers that wrote the model's tokenizer is the one that reads it.
A limit: llama.cpp tests its converter on transformers 4.57.6 (its
``requirements/requirements-convert_legacy_llama.txt``), not on this install's.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from actuator.actuators.export import export_backend_native
from actuator.actuators.quantize import (
    EXPORT_LOG,
    GGUF_DEFAULT,
    GGUF_TYPES,
    TORCHAO_SCHEMES,
    TORCHAO_UNSUPPORTED,
)
from actuator.cli._render import labelled
from actuator.errors import ActuatorRefusal, install_command

__all__ = ["BLOCKED_RECORD", "add_export_arguments", "add_push_arguments", "export", "push"]

BLOCKED_RECORD = "blocked-export.json"
"""The record ``actuator export --export-anyway`` writes beside the files it exports: that the
run's gate blocked this model, which run it is, and the identity of the weights it was exported
from, so the verdict travels with the bytes the receipt's own does not reach."""


def add_export_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "artifact",
        help=(
            "a model directory or a run's: a run's folder (the model it kept), its export-native, "
            "the LoRA adapter a run kept alone (export-adapter, merged onto the model it started "
            "from for every format but --adapter), or any saved model or LoRA adapter"
        ),
    )
    form = parser.add_mutually_exclusive_group(required=True)
    form.add_argument(
        "--gguf", action="store_true", help="GGUF, the file Ollama, LM Studio and llama.cpp run"
    )
    form.add_argument(
        "--merged",
        "--merge",
        dest="merged",
        action="store_true",
        help="a standalone Hugging Face checkpoint (merges a LoRA adapter onto its original)",
    )
    form.add_argument(
        "--torchao",
        nargs="?",
        const="",  # given without a scheme: a QAT run's own (export resolves it)
        metavar="SCHEME",
        help=(
            "a checkpoint quantized by torchao, which transformers and vLLM load, in one of "
            "training.qat_scheme's schemes (Unsloth's names); without SCHEME, a run trained "
            "with one exports in it: "
            + "; ".join(f"{name}: {what}" for name, what in TORCHAO_SCHEMES.items())
            + f". Not written on this install: {', '.join(TORCHAO_UNSUPPORTED)}"
        ),
    )
    form.add_argument(
        "--vllm",
        metavar="SCHEME",
        help=(
            "a checkpoint vLLM serves, quantized by llm-compressor to its scheme (W4A16, W8A8, "
            "FP8_DYNAMIC, NVFP4, ...); llm-compressor runs in its own environment, which the "
            "installer adds with --with-llmcompressor"
        ),
    )
    form.add_argument(
        "--mlx", action="store_true", help="MLX, which mlx_lm and LM Studio load on a Mac"
    )
    form.add_argument(
        "--adapter",
        action="store_true",
        help="the LoRA adapter a run kept, unmerged, to load beside the original model",
    )
    parser.add_argument(
        "--quant",
        default=None,
        metavar="T1,T2,...",
        help=(
            f"with --gguf: one or more of llama-quantize's types, comma-separated, each written "
            f"from one conversion: {GGUF_DEFAULT} (default; about a third of f16's size), q8_0, "
            f"q6_k, q5_k_m, q4_k_s, q3_k_m, iq3_xs, q2_k, f16, bf16 and every other type "
            f"llama.cpp lists"
        ),
    )
    parser.add_argument(
        "--imatrix",
        action="store_true",
        help=(
            "with --gguf: quantize with an importance matrix built from the run's own training "
            "rows (llama-imatrix), for better small types; ARTIFACT must be a run folder, its "
            "export-adapter, or its export-native"
        ),
    )
    parser.add_argument(
        "--ollama",
        default=None,
        metavar="NAME",
        help=(
            "with --gguf: also add the model to Ollama under NAME (`ollama create`); with several "
            "types, one model per type, NAME:<type>. A NAME Ollama already has is refused unless "
            "--replace is given"
        ),
    )
    parser.add_argument(
        "--ollama-replace",
        "--replace",
        dest="ollama_replace",
        action="store_true",
        help="with --ollama: replace the model of that name Ollama already has",
    )
    parser.add_argument(
        "--converter",
        default=None,
        metavar="PATH",
        help=(
            "with --gguf: a GGUF converter to use instead of the one Actuator installs, for "
            "example llama.cpp's convert_hf_to_gguf.py; a converter script runs under Actuator's "
            "Python and needs its own requirements there; or give the command that runs it"
        ),
    )
    parser.add_argument(
        "--q-bits",
        type=int,
        choices=(4, 8),
        default=None,
        help="with --mlx: quantize to 4 or 8 bits per weight (default: the weights' own type)",
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help=(
            "do not judge a run's quantized GGUF files against its 16-bit model on the run's "
            "unseen rows (judged by default)"
        ),
    )
    parser.add_argument(
        "--export-anyway",
        action="store_true",
        help=(
            "export a model the run's gate blocked: ARTIFACT is that run's folder, "
            "export-native.scoring, or adapter; the export says it was blocked"
        ),
    )
    parser.add_argument("--out", required=True, metavar="DIR", help="a new or empty directory")
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help=(
            "print every detail instead of the short account: with --gguf the converter's, the "
            "quantizer's and the comparison's own output as they run (by default it goes to the file "
            f"DIR{EXPORT_LOG}, beside DIR); each file's identity; and the libraries' warnings"
        ),
    )


def add_push_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "artifact",
        help="a run's directory (its export-adapter or export-native is pushed), its "
        "export-adapter or export-native, or a directory `actuator export` wrote",
    )
    parser.add_argument(
        "--repo",
        required=True,
        metavar="NAME",
        help="the Hugging Face repository: owner/name, or name in your own account",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="make a new repository public (default: private)",
    )
    parser.add_argument(
        "--export-anyway",
        action="store_true",
        help=(
            "upload a model the run's gate held back (that run's folder, export-native.scoring or "
            "adapter, which it keeps); its model card says it was held back"
        ),
    )


def _run_export_sibling(model: Path) -> Path | None:
    """When ``model`` is a missing ``export-adapter`` or ``export-native`` inside a run folder
    that saved the other one, return that existing sibling path."""
    expanded = model.expanduser()
    if expanded.exists() or expanded.name not in ("export-adapter", "export-native"):
        return None
    if not (expanded.parent / "receipt.json").is_file():
        return None
    other = "export-native" if expanded.name == "export-adapter" else "export-adapter"
    sibling_expanded = expanded.parent / other
    if (sibling_expanded / "config.json").is_file() or (
        sibling_expanded / "adapter_config.json"
    ).is_file():
        return model.parent / other
    return None


def _model_dir(path: str, flag: str) -> Path:
    model = Path(path)
    if not ((model / "config.json").is_file() or (model / "adapter_config.json").is_file()):
        sibling = _run_export_sibling(model)
        if sibling is not None:
            raise ActuatorRefusal(
                f"{model} does not exist (this run saved {sibling}); "
                f"pass {model.parent} or {sibling} instead."
            )
        raise ActuatorRefusal(
            f"{flag} {model} is not a model directory (no config.json or adapter_config.json). "
            f"Give a run directory, its export-adapter or export-native directory, or any "
            f"save_pretrained model or LoRA adapter directory."
        )
    return model


def _blended(run: Path) -> bool:
    """Whether the run's gate judged a blend of its trained model and the original
    (``transform.merge_back``): its receipt's flow holds the ``merge back`` stage
    (``recipes/flows.py`` ``after_training``), and ``_merge_back`` removed the adapter."""
    from actuator.audit.receipt import read_receipt

    return any(stage.get("name") == "merge back" for stage in read_receipt(run).get("flow", []))


def export(args: Any) -> int:
    """Write ARTIFACT in the one format asked, into ``--out``. A run's folder stands for the model
    it kept (``quantize.kept_model``, the one rule push, chat, judging and the app find it by). A
    LoRA adapter (the one a run kept alone as its model, ``quantize.run_adapter``, or any other) is
    copied for ``--adapter`` and, for every other format, merged onto the model it started from
    first (``quantize.merged``), into a folder beside ``--out`` that is removed once the export
    ends."""
    from actuator.actuators import quantize

    candidate = Path(args.artifact)
    if (candidate / "receipt.json").is_file():  # a run's folder: the model it kept
        found = quantize.kept_model(candidate)
        if found is None:
            raise ActuatorRefusal(
                f"The run in {candidate} kept no model to export (`actuator explain {candidate}` "
                f"says how it ended). Nothing was exported."
            )
        candidate = found[0]
    kept = quantize.run_adapter(candidate, export_anyway=args.export_anyway)
    model = candidate if kept is not None else _model_dir(str(candidate), "the artifact")
    given = {"--quant": args.quant, "--imatrix": args.imatrix, "--ollama": args.ollama}
    given["--converter"] = args.converter
    gguf_only = [flag for flag, value in given.items() if value]
    if gguf_only and not args.gguf:
        them = "it" if len(gguf_only) == 1 else "them"
        raise ActuatorRefusal(
            f"{', '.join(gguf_only)} go with --gguf, and this export is not a GGUF. Leave {them} "
            f"out, or export --gguf. Nothing was exported."
        )
    if args.q_bits is not None and not args.mlx:
        raise ActuatorRefusal(
            "--q-bits goes with --mlx. Leave it out, or export --mlx. Nothing was exported."
        )
    if args.ollama_replace and not args.ollama:
        raise ActuatorRefusal(
            "--replace goes with --ollama NAME: it replaces the model of that name Ollama already "
            "has. Leave it out, or add --ollama NAME. Nothing was exported."
        )
    if args.ollama:
        quantize.refuse_without_ollama()
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            f"--out {out} already exists and is not an empty directory; export writes a "
            f"new one and never replaces a model. Pass a new --out."
        )
    if kept is None and quantize.is_adapter(model):  # a LoRA adapter of no run's record
        kept = (None, model, False)
    if kept is not None:
        run, adapter, blocked = kept
        if args.export_anyway and not blocked:
            raise ActuatorRefusal(
                f"--export-anyway exports a model a run's gate blocked, and {adapter} is not one"
                + (f": the run in {run} exported it itself" if run is not None else "")
                + ". Leave out --export-anyway. Nothing was exported."
            )
        if args.adapter:
            return _write(args, adapter, out, run, blocked=blocked, adapter=adapter)
        return _write(args, adapter, out, run, blocked=blocked, kept_as=adapter)
    try:
        from actuator.recipes.pipeline import SCORED_EXPORT
    except ImportError:
        try:
            from actuator.recipes.flows import SCORED_EXPORT
        except ImportError:
            SCORED_EXPORT = "export-native.scoring"

    candidate = model.expanduser().absolute()
    has_receipt = (candidate / "receipt.json").is_file() or (
        candidate.name in ("export-native", SCORED_EXPORT)
        and (candidate.parent / "receipt.json").is_file()
    )
    associated = (
        quantize.run_export(model, export_anyway=args.export_anyway) if has_receipt else None
    )
    run = associated[0] if associated is not None else None
    blocked = associated is not None and associated[1].name == SCORED_EXPORT
    held = quantize.held_back_by(candidate) if associated is None else None
    if held is not None:  # another model inside a run whose gate blocked its export
        quantize.refuse_held(held, candidate, export_anyway=args.export_anyway)
        run, blocked = held, True
    if args.export_anyway and not blocked:
        raise ActuatorRefusal(
            f"--export-anyway exports a model a run's gate blocked (that run's "
            f"export-native.scoring or adapter), and {model} is not one. Leave out "
            f"--export-anyway. Nothing was exported."
        )
    return _write(args, model, out, run, blocked=blocked)


def _write(
    args: Any,
    model: Path,
    out: Path,
    run: Path | None,
    *,
    blocked: bool,
    adapter: Path | None = None,
    kept_as: Path | None = None,
) -> int:
    """Write ``model`` (of the run in ``run``, ``None`` for any other) in the format ``args``
    asks, into ``out``. ``adapter``: the LoRA adapter a run kept alone, copied as it is for
    ``--adapter``; ``kept_as``: that adapter (``model``), merged onto its original once every
    check of the format that needs no weights has passed (:func:`_whole`)."""
    from actuator.actuators import quantize

    source = kept_as or model
    if args.gguf:
        return _gguf(args, model, out, run, blocked=blocked, kept_as=kept_as)
    if args.adapter and adapter is None and run is None:
        raise ActuatorRefusal(
            f"--adapter copies a LoRA adapter, and {model} is neither a LoRA adapter directory "
            f"nor a run's export. Give a run directory, its export-adapter or export-native, or "
            f"an adapter directory. Nothing was exported."
        )
    if args.adapter and run is not None and _blended(run):
        raise ActuatorRefusal(
            f"This run blended its trained model back toward the original (transform.merge_back), "
            f"so the model its gate judged is the blend, and an adapter alone is not that model: "
            f"the run keeps none. Export the whole model instead: actuator export {model} --gguf "
            f"--out <dir> (or --torchao, --vllm, --mlx), or copy {model} as it is. Nothing was "
            f"exported."
        )
    scheme = trained = None
    if args.torchao is not None:
        # Without a scheme, the one the run trained for, as Unsloth's save_pretrained_torchao
        # quantizes a model trained with qat_scheme when it is given no config.
        trained = quantize.qat_scheme(run) if run is not None else None
        scheme = args.torchao or trained
        if not scheme:
            raise ActuatorRefusal(
                f"--torchao needs a scheme: {', '.join(TORCHAO_SCHEMES)}. Without one it takes "
                f"the scheme a run trained for (training.qat_scheme), and {model} is not the "
                f"export of such a run. Nothing was exported."
            )
        quantize.torchao_ready(model, scheme, as_trained=scheme == trained)
    elif args.vllm:
        quantize.vllm_ready(model)
    elif args.mlx:
        quantize.mlx_ready(model)
    with _whole(run, kept_as, model, out) as whole:
        if out.exists():  # empty: the checkpoint directory takes its place
            out.rmdir()
        if args.merged:
            # The adapter merged onto its original moves into place; a whole model is copied
            # as it is.
            artifact = export_backend_native(whole, out, exporter=_move if kept_as else _copy)
            what = "your merged Hugging Face model"
            then = f"AutoModelForCausalLM.from_pretrained({str(out)!r}) loads it"
        elif scheme is not None:
            artifact = quantize.torchao(whole, out, scheme, as_trained=scheme == trained)
            what = f"your model, quantized to {scheme} by torchao"
            then = f"AutoModelForCausalLM.from_pretrained({str(out)!r}) loads it; so does vllm serve"
        elif args.vllm:
            # The run's own rows calibrate a scheme with static activation scales; llm-compressor
            # decides which schemes need them, and refuses one without them (runner.py).
            rows = quantize.training_rows(run) if run is not None else None
            calibration = (
                quantize.calibration_texts(
                    whole, rows, chat=quantize.trained_as_chat(run, rows)
                )
                if rows is not None
                else None
            )
            artifact = quantize.vllm(whole, out, args.vllm, calibration=calibration)
            what = f"your model, quantized to {args.vllm} for vLLM"
            then = f"vllm serve {out}"
        elif args.mlx:
            artifact = quantize.mlx(whole, out, args.q_bits)
            bits = f", quantized to {args.q_bits} bits" if args.q_bits is not None else ""
            what = f"your model for MLX{bits}"
            then = f"mlx_lm.generate --model {out} --prompt 'Hello' (or open it in LM Studio)"
        else:
            artifact = quantize.adapter(run, out, adapter)
            what = "the LoRA adapter, to load beside the original model"
            then = f"PEFT's PeftModel.from_pretrained(original_model, {str(out)!r}) loads it"
            if run is not None and quantize.adapter_takes_template(run, model):
                what += " once this run's chat template is copied onto it"
                then = (
                    f"first copy this run's chat template onto the original model, as training "
                    f"did: trl.clone_chat_template(original_model, "
                    f"AutoTokenizer.from_pretrained({str(out)!r}), {str(out)!r}); then {then}"
                    + ("" if adapter is not None else f". Or use the trained model itself, {model}")
                )
    _record_blocked(out, run, source, blocked)
    if blocked:
        what += f"; exported though the run's gate blocked it ({BLOCKED_RECORD} beside it says so)"
    if args.verbose:
        print(f"  wrote {artifact.path}")
        print(f"    {artifact.format}, {len(artifact.files)} files, {artifact.digest}")
        print(f"  next: {then}")
    else:
        for line in [*labelled("Saved", [f"{artifact.path} ({what})"]),
                     *labelled("Next", [then])]:
            print(line)
    return 0


@contextlib.contextmanager
def _whole(run: Path | None, adapter: Path | None, model: Path, out: Path) -> Iterator[Path]:
    """The whole model an export writes: ``model`` itself, or, where ``adapter`` (a LoRA adapter
    kept alone) is given, it merged onto its original (``quantize.merged``) in a folder beside
    ``--out`` that is removed once the export ends."""
    if adapter is None:
        yield model
        return
    from actuator.actuators import quantize

    where = Path(os.path.abspath(out))
    staging = where.with_name(f".{where.name}.merged")
    if staging.exists():
        shutil.rmtree(staging)  # a merge an earlier export of this --out left
    try:
        yield quantize.merged(run, adapter, staging)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _copy(source: Path, path: Path) -> None:
    shutil.copytree(source, path)


def _move(source: Path, path: Path) -> None:
    """A merge staged beside ``--out`` (``export``) put in place: a rename on the same disk."""
    shutil.move(str(source), str(path))


def _record_blocked(out: Path, run: Path | None, model: Path, blocked: bool) -> None:
    """Write :data:`BLOCKED_RECORD` into ``out`` where ``model`` is a blocked run's kept weights:
    the run, that its gate blocked the export, the identity of the weights exported (the
    receipt's ``export.kept``) and how to read why; nothing otherwise."""
    if not blocked or run is None:
        return
    import json

    from actuator.audit.receipt import read_receipt

    kept = (read_receipt(run).get("export") or {}).get("kept") or {}
    record = {
        "schema": "actuator.blocked-export/v1",
        "exported_anyway": True,
        "run": str(run.resolve()),
        "from": {"path": str(model.resolve()), "digest": kept.get("digest")},
        "note": (
            f"The run's gate blocked this model's export; it was exported with "
            f"`actuator export --export-anyway`. `actuator explain {run.resolve()}` says why the "
            f"gate blocked it."
        ),
    }
    (out / BLOCKED_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _gguf(
    args: Any,
    model: Path,
    out: Path,
    run: Path | None,
    *,
    blocked: bool = False,
    kept_as: Path | None = None,
) -> int:
    from actuator.actuators import quantize

    asked = [kind.strip().lower() for kind in (args.quant or GGUF_DEFAULT).split(",")]
    types = list(dict.fromkeys(kind for kind in asked if kind))
    unknown = [kind for kind in types if kind not in GGUF_TYPES]
    if not types or unknown:
        named = ", ".join(unknown) or "no type"
        raise ActuatorRefusal(
            f"--quant {args.quant}: {named} is not one of llama-quantize's types, which are "
            f"{', '.join(GGUF_TYPES)}. Nothing was exported."
        )
    names = quantize.ollama_names(args.ollama, types) if args.ollama else []
    quantize.refuse_taken_ollama(names, replace=args.ollama_replace)
    calibration = None
    if args.imatrix:
        rows = quantize.training_rows(run) if run is not None else None
        if rows is None:
            why = (
                f"the run in {run} trained on rows that are not a file on this computer"
                if run is not None
                else f"{model} is not a run folder, export-adapter, or export-native"
            )
            raise ActuatorRefusal(
                f"--imatrix builds the importance matrix from a run's own training rows, and "
                f"{why}. Give a run folder (or its export-adapter or export-native) whose "
                f"training rows are on this computer, or leave out --imatrix. Nothing was exported."
            )
        calibration = quantize.calibration_texts(
            model, rows, chat=quantize.trained_as_chat(run, rows)
        )
    if kept_as is not None:
        # A LoRA adapter kept alone is merged first (_whole): every check that needs none of
        # its weights, llama.cpp's tools fetched included, comes before that work.
        quantize.gguf_ready(
            model,
            types,
            converter=args.converter,
            imatrix=calibration is not None,
            verbose=args.verbose,
        )
    # By default the tools' own output goes to the file DIR.export.log beside --out, never into
    # it (--out is what push uploads), and each step is one plain line; -v streams it here, as
    # the tools print it. Absolute, so --out . or .. puts it beside that folder too.
    where = Path(os.path.abspath(out))
    log = None if args.verbose else where.with_name(where.name + EXPORT_LOG)
    making = None
    if log is not None:
        files = "a GGUF file" if len(types) == 1 else f"{len(types)} GGUF files"
        what = f"{files} of {model} ({', '.join(types)}), for Ollama and LM Studio, in {out}"
        making = labelled("Making", [what])[0]
    with _whole(run, kept_as, model, out) as whole:
        written = quantize.gguf(
            whole,
            out,
            types,
            converter=args.converter,
            calibration=calibration,
            system=quantize.system_prompt(run) if run is not None else None,
            judge_run=None if run is None or args.no_judge else run,
            log=log,
            making=making,
        )
    _record_blocked(out, run, kept_as or model, blocked)

    ollama = shutil.which("ollama") if names else None
    # Asked again now, minutes after the first check: a model added to Ollama under one of these
    # names while the export ran is not replaced either, unless --replace says to.
    taken = [] if ollama is None or args.ollama_replace else quantize.ollama_taken(names)
    if taken is None:
        create = "; ".join(
            f"ollama create {name} -f {modelfile}"
            for (_, _, modelfile), name in zip(written, names, strict=True)
        )
        raise ActuatorRefusal(
            f"the GGUF files and their Modelfiles are in {out}, but Ollama did not answer when "
            f"asked which models it has (`ollama list` failed; is it running?), so nothing was "
            f"added to it: a model it already has under {', '.join(names)} would be replaced. "
            f"Once Ollama is running, run: {create}"
        )
    if taken:
        create = "; ".join(
            f"ollama create {name} -f {modelfile}"
            for (_, _, modelfile), name in zip(written, names, strict=True)
            if name in taken
        )
        raise ActuatorRefusal(
            f"the GGUF files and their Modelfiles are in {out}, but Ollama now has a model named "
            f"{', '.join(taken)} (added while this export ran), so nothing was added to Ollama "
            f"and nothing in it was replaced. To replace it, run: {create}; or run the same with "
            f"another name.",
            code="ollama_name_taken",
            facts={"names": taken},
        )
    if ollama is not None:
        for (_, _, modelfile), name in zip(written, names, strict=True):
            print(
                f"  creating the Ollama model {name} (ollama create)"
                if log is None
                else f"Adding it to Ollama as {name} ...",
                flush=True,
            )
            # Captured: ollama create redraws its progress with terminal escapes whether or not
            # it writes to a terminal (cmd/cmd.go CreateHandler, progress/progress.go), which
            # fill a log.
            created = subprocess.run(
                [ollama, "create", name, "-f", str(modelfile)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                check=False,
            )
            if created.returncode != 0:
                print(created.stdout, end="", file=sys.stderr)  # Ollama's, above the refusal
                raise ActuatorRefusal(
                    f"the GGUF files and their Modelfiles are in {out}, but ollama create {name} "
                    f"exited {created.returncode} (its output is above). Once Ollama is running, "
                    f"run: ollama create {name} -f {modelfile}"
                )
    if names and ollama is None:  # gone since the export began (refuse_without_ollama)
        raise ActuatorRefusal(
            f"the GGUF files and their Modelfiles are in {out}, but Ollama is not installed on "
            f"this computer, so {', '.join(names)} was not created. Install it from "
            f"https://ollama.com/download, then run: ollama create {names[0]} -f "
            f"{written[0][2]}",
            code="ollama_missing",
        )
    judged = out / "quantized.json"  # written by the judgement alone, into a new --out

    # Printed last, so a log's tail (the web app's) shows the files.
    if log is not None:
        _gguf_account(written, judged, log, names, blocked=blocked)
        return 0
    if blocked:
        print(f"  exported though the run's gate blocked it; {out / BLOCKED_RECORD} says so")
    for kind, artifact, modelfile in written:
        meta = artifact.metadata
        # The file's own hash: sha256sum's, and Ollama's blob's.
        with open(artifact.path, "rb") as stream:
            file_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        print(f"  wrote {artifact.path}")
        print(f"    sha256 of {Path(artifact.path).name}: {file_sha256}")
        print(f"    GGUF v{meta['gguf_version']}, {meta['tensor_count']} tensors, {kind}")
        print(f"  wrote {modelfile}")
    if judged.is_file():
        print(f"  wrote {judged}: each quantized file against the 16-bit model")
    if not names:
        for _, artifact, modelfile in written:
            print(
                f"  next: ollama create <name> -f {modelfile}   (or open {artifact.path} in "
                f"LM Studio)"
            )
    else:
        for name in names:
            print(f"  created the Ollama model {name}")
            print(f"  next: ollama run {name}")
    return 0


def _gguf_account(
    written: list[Any],
    judged: Path,
    log: Path,
    names: list[str],
    *,
    blocked: bool = False,
) -> None:
    """A GGUF export's short account: the files written, the log of the tools' own output, and
    how to run the model, as the full lines in :func:`_gguf` say it; ``blocked``: that the run's
    gate blocked the model, exported anyway."""
    anyway = "; exported though the run's gate blocked it" if blocked else ""
    saved = []
    for kind, artifact, modelfile in written:
        saved += [
            f"{artifact.path} (your model, {kind}{anyway})",
            f"{modelfile} (what Ollama reads to add it)",
        ]
    if blocked:
        record = Path(written[0][1].path).parent / BLOCKED_RECORD
        saved.append(f"{record} (the record that the run's gate blocked this model)")
    if judged.is_file():
        saved.append(f"{judged} (how each smaller file compares with the full-size model)")
    lines = labelled("Saved", [*saved, f"{log} (the tools' own output)"])
    if not names:
        lines += labelled(
            "Next",
            [
                f"ollama create NAME -f {modelfile}   (choose any NAME; or open {artifact.path} "
                f"in LM Studio)"
                for _, artifact, modelfile in written
            ],
        )
    else:
        lines += labelled("Added", [f"to Ollama as {name}" for name in names])
        lines += labelled("Next", [f"ollama run {name}" for name in names])
    for line in lines:
        print(line)


def push(args: Any) -> int:
    """Upload ARTIFACT to the Hub repository ``--repo``, private unless ``--public``."""
    model = Path(args.artifact)
    sibling = _run_export_sibling(model)
    if sibling is not None:
        raise ActuatorRefusal(
            f"{model} does not exist (this run saved {sibling}); "
            f"pass {model.parent} or {sibling} instead."
        )
    try:
        from actuator.actuators.hub import push as upload

        url = upload(
            args.artifact,
            args.repo,
            private=not args.public,
            export_anyway=bool(getattr(args, "export_anyway", False)),
        )
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("huggingface_hub"):
            raise
        from actuator import engine

        raise ActuatorRefusal(
            f"actuator push needs the [trl] extra ({exc.name} is not installed): "
            f"{install_command('trl')}",
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        ) from exc
    print(f"  pushed to {url}")
    return 0
