"""``actuator export`` and ``actuator push``: put a trained model where it runs, or share it.
Their parsers live here, with their handlers, so the command's owner owns both:
``cli/_main.py`` calls :func:`add_export_arguments` and :func:`add_push_arguments`.

Both are thin over :mod:`actuator.actuators.quantize` and :mod:`actuator.actuators.hub`.
``export`` writes exactly one format into ``--out``:

* ``--gguf [--quant T1,T2,...] [--imatrix] [--ollama NAME]``: llama.cpp's converter once, then
  ``llama-quantize`` for each type (``q4_k_m`` by default), an Ollama ``Modelfile`` beside each
  file (with a run's system prompt), and ``ollama create`` with ``--ollama``.
  ``scripts/install.sh`` places the tools in the install's environment directory;
  ``--converter`` names another converter.
* ``--torchao [SCHEME]`` (``training.qat_scheme``'s names; a QAT run's own scheme when none is
  given), ``--vllm SCHEME`` (llm-compressor, in its own environment) and
  ``--mlx [--q-bits 4|8]``: a quantized checkpoint directory at ``--out``.
* ``--adapter``: the LoRA adapter a run kept, unmerged, at ``--out``.

A run whose gate blocked its export keeps the weights its final measurement scored in
``export-native.scoring`` (``flows.SCORED_EXPORT``), and its adapter; ``export`` takes that folder
only with ``--export-anyway``, once the user has the verdict, and then writes it in any of the
formats above, saying in its account and in ``blocked-export.json`` beside the files that the gate
blocked it (:data:`BLOCKED_RECORD`). The run's receipt, written when the run ended, is not
rewritten.

ARTIFACT is a model directory. When it is a run's ``export-native``, its parent is the run: the
run's own training rows calibrate ``--imatrix`` and a static ``--vllm`` scheme, its adapter is what
``--adapter`` copies, and each quantized GGUF file is judged against the 16-bit file it was
quantized from, on the run's unseen rows (``actuator.eval.quantized.judge_export``, into
``<out>/quantized.json``; ``--no-judge`` skips it).

The installed converter runs under this install's own interpreter, as Unsloth's and Axolotl's
exports run it, so the transformers that wrote the model's tokenizer is the one that reads it.
A limit: llama.cpp tests its converter on transformers 4.57.6 (its
``requirements/requirements-convert_legacy_llama.txt``), not on this install's.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from actuator.actuators.quantize import (
    EXPORT_LOG,
    GGUF_DEFAULT,
    GGUF_TYPES,
    TORCHAO_SCHEMES,
    TORCHAO_UNSUPPORTED,
)
from actuator.cli._render import labelled
from actuator.errors import ActuatorRefusal

__all__ = ["BLOCKED_RECORD", "add_export_arguments", "add_push_arguments", "export", "push"]

BLOCKED_RECORD = "blocked-export.json"
"""The record ``actuator export --export-anyway`` writes beside the files it exports: that the
run's gate blocked this model, which run it is, and the identity of the weights it was exported
from, so the verdict travels with the bytes the receipt's own does not reach."""


def add_export_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "artifact",
        help="a model or run directory: a run folder, its export-adapter or export-native, or any saved model/adapter",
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
        help="a standalone 16-bit merged Hugging Face checkpoint (auto-merges LoRA adapters)",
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
            "rows (llama-imatrix), for better small types; ARTIFACT must be a run's export-native"
        ),
    )
    parser.add_argument(
        "--ollama",
        default=None,
        metavar="NAME",
        help=(
            "with --gguf: also add the model to Ollama under NAME (`ollama create`); with several "
            "types, one model per type, NAME:<type>"
        ),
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
            "print every detail instead of the short account: with --gguf the converter's and "
            "the quantizer's own output as they run (by default it goes to the file "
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
            "push a model a run's gate blocked (that run's folder, export-native.scoring, "
            "or adapter); the uploaded model card records that the gate blocked it"
        ),
    )


def _model_dir(path: str, flag: str) -> Path:
    model = Path(path)
    if not ((model / "config.json").is_file() or (model / "adapter_config.json").is_file()):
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
    """Write ARTIFACT in the one format asked, into ``--out``."""
    from actuator.actuators import quantize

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
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            f"--out {out} already exists and is not an empty directory; export writes a "
            f"new one and never replaces a model. Pass a new --out."
        )
    try:
        from actuator.recipes.pipeline import ADAPTER_DIR, EXPORT_ADAPTER_DIR, SCORED_EXPORT
    except ImportError:
        try:
            from actuator.recipes.flows import ADAPTER_DIR, EXPORT_ADAPTER_DIR, SCORED_EXPORT
        except ImportError:
            ADAPTER_DIR = "adapter"
            EXPORT_ADAPTER_DIR = "export-adapter"
            SCORED_EXPORT = "export-native.scoring"

    raw_path = Path(args.artifact)
    candidate = raw_path.expanduser().absolute()
    has_receipt = (candidate / "receipt.json").is_file() or (
        candidate.name in ("export-native", EXPORT_ADAPTER_DIR, SCORED_EXPORT, ADAPTER_DIR)
        and (candidate.parent / "receipt.json").is_file()
    )
    if has_receipt:
        associated = quantize.run_export(candidate, export_anyway=args.export_anyway)
        assert associated is not None
        run, model = associated
        blocked = quantize.is_blocked_export(run, model)
        if not quantize.is_model_dir(model):
            _model_dir(str(model), "the artifact")
    else:
        model = _model_dir(args.artifact, "the artifact")
        run = None
        blocked = False

    if args.export_anyway and not blocked:
        raise ActuatorRefusal(
            f"--export-anyway exports a model a run's gate blocked (that run's "
            f"export-native.scoring or adapter), and {model} is not one. Leave out "
            f"--export-anyway. Nothing was exported."
        )
    if args.gguf:
        return _gguf(args, model, out, run, blocked=blocked)
    if args.adapter and run is None and not quantize.is_adapter_dir(model):
        raise ActuatorRefusal(
            f"--adapter copies a LoRA adapter, and {model} is neither a LoRA adapter directory "
            f"nor a run's export. Give a run directory, its export-adapter, or an adapter "
            f"directory. Nothing was exported."
        )
    if args.adapter and run is not None and _blended(run):
        raise ActuatorRefusal(
            f"This run blended its trained model back toward the original (transform.merge_back), "
            f"so the model its gate judged is the blend, and an adapter alone is not that model: "
            f"the run keeps none. Export the whole model instead: actuator export {model} --gguf "
            f"--out <dir> (or --torchao, --vllm, --mlx), or copy {model} as it is. Nothing was "
            f"exported."
        )
    if out.exists():  # empty: the checkpoint directory takes its place
        out.rmdir()
    if getattr(args, "merged", False):
        artifact = quantize.merged(model, out, run=run)
        what = "your merged 16-bit Hugging Face model"
        then = f"AutoModelForCausalLM.from_pretrained({str(out)!r}) loads it"
    elif args.torchao is not None:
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
        artifact = quantize.torchao(model, out, scheme, as_trained=scheme == trained, run=run)
        what = f"your model, quantized to {scheme} by torchao"
        then = f"AutoModelForCausalLM.from_pretrained({str(out)!r}) loads it; so does vllm serve"
    elif args.vllm:
        # The run's own rows calibrate a scheme with static activation scales; llm-compressor
        # decides which schemes need them, and refuses one without them (runner.py).
        rows = quantize.training_rows(run) if run is not None else None
        calibration = quantize.calibration_texts(model, rows) if rows is not None else None
        artifact = quantize.vllm(model, out, args.vllm, calibration=calibration, run=run)
        what = f"your model, quantized to {args.vllm} for vLLM"
        then = f"vllm serve {out}"
    elif args.mlx:
        artifact = quantize.mlx(model, out, args.q_bits, run=run)
        bits = f", quantized to {args.q_bits} bits" if args.q_bits is not None else ""
        what = f"your model for MLX{bits}"
        then = f"mlx_lm.generate --model {out} --prompt 'Hello' (or open it in LM Studio)"
    else:
        source_adapter = model if quantize.is_adapter_dir(model) else run
        assert source_adapter is not None
        artifact = quantize.adapter(source_adapter, out)
        what = "the LoRA adapter, to load beside the original model"
        then = f"PEFT's PeftModel.from_pretrained(original_model, {str(out)!r}) loads it"
        if run is not None and quantize.adapter_takes_template(run, model):
            what += " once this run's chat template is copied onto it"
            then = (
                f"first copy this run's chat template onto the original model, as training did: "
                f"trl.clone_chat_template(original_model, "
                f"AutoTokenizer.from_pretrained({str(out)!r}), {str(out)!r}); then {then}. Or use "
                f"the trained model itself, {model}"
            )
    _record_blocked(out, run, model, blocked)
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


def _gguf(args: Any, model: Path, out: Path, run: Path | None, *, blocked: bool = False) -> int:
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
    calibration = None
    if args.imatrix:
        rows = quantize.training_rows(run) if run is not None else None
        if rows is None:
            why = (
                f"the run in {run} trained on rows that are not a file on this computer"
                if run is not None
                else f"{model} is not a run's export-native"
            )
            raise ActuatorRefusal(
                f"--imatrix builds the importance matrix from a run's own training rows, and "
                f"{why}. Give a run's export-native whose training rows are on this computer, or "
                f"leave out --imatrix. Nothing was exported."
            )
        calibration = quantize.calibration_texts(model, rows)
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
    written = quantize.gguf(
        model,
        out,
        types,
        converter=args.converter,
        calibration=calibration,
        system=quantize.system_prompt(run) if run is not None else None,
        judge_run=None if run is None or args.no_judge else run,
        log=log,
        making=making,
        run=run,
    )
    _record_blocked(out, run, model, blocked)

    ollama = shutil.which("ollama") if names else None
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
    judged = out / "quantized.json"  # written by the judgement alone, into a new --out

    # Printed last, so a log's tail (the web app's) shows the files.
    if log is not None:
        _gguf_account(written, judged, log, names, ollama, blocked=blocked)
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
    elif ollama is None:
        for (_, _, modelfile), name in zip(written, names, strict=True):
            print(
                f"  Ollama is not installed on this computer, so {name} was not created. "
                f"Install it from https://ollama.com/download, then run: "
                f"ollama create {name} -f {modelfile}"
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
    ollama: str | None,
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
    lines = labelled("Saved", [*saved, f"{log} (the converter's and the quantizer's own output)"])
    if not names:
        lines += labelled(
            "Next",
            [
                f"ollama create NAME -f {modelfile}   (choose any NAME; or open {artifact.path} "
                f"in LM Studio)"
                for _, artifact, modelfile in written
            ],
        )
    elif ollama is None:
        lines += labelled(
            "Next",
            [
                f"Ollama is not installed on this computer, so {name} was not created. Install it "
                f"from https://ollama.com/download, then run: ollama create {name} -f {modelfile}"
                for (_, _, modelfile), name in zip(written, names, strict=True)
            ],
        )
    else:
        lines += labelled("Added", [f"to Ollama as {name}" for name in names])
        lines += labelled("Next", [f"ollama run {name}" for name in names])
    for line in lines:
        print(line)


def push(args: Any) -> int:
    """Upload ARTIFACT to the Hub repository ``--repo``, private unless ``--public``."""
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
        raise ActuatorRefusal(
            f"actuator push needs the [trl] extra ({exc.name} is not installed): "
            f'pip install "actuator-train[trl]"'
        ) from exc
    print(f"  pushed to {url}")
    return 0
