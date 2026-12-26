"""``actuator compress {rotate|prune|recover|prune-gguf|slice-mlp|trim-vocab|compose-prompts}``."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from actuator import ExportResult
from actuator.actuators import quantize
from actuator.actuators._calibration import read_corpus_texts
from actuator.actuators._quantize_gguf import _parse_trim_spec
from actuator.cli._render import labelled, show
from actuator.cli.commands.export_helpers import accept, check_empty_out
from actuator.cli.declare import add_actions, arg, as_json, flag, given, taken
from actuator.compress import moe_prune, structural_judge as judge, vocab_trim
from actuator.compress._gguf_io import UNQUANTIZED_TYPES, read_gguf_header
from actuator.compress.eora import recover_eora
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json
from actuator.recipes import compat, hardware
from actuator.runtime._process import stops_on_sigterm

COMMAND = "compress"
_EXPORT_ANYWAY = flag("allow transforming a model whose run gate blocked export", False)
_OUT = flag("a new or empty directory", metavar="DIR", required=True)
_GGUF_OUT = flag("output directory or .gguf file path", metavar="PATH", required=True)
_PLAN = flag("validate compatibility and print execution plan without writing", False)

RotateFlags = {
    "model": arg("a 16-bit HF model directory, run directory, or HF Hub ID"),
    "out": _OUT,
    "rotations": flag("comma-separated rotations: r1, r2, or r1,r2", "r1,r2", "LIST"),
    "block_size": flag("optional Hadamard block size (default: auto)", int, "INT"),
    "export_anyway": _EXPORT_ANYWAY,
}
PruneFlags = {
    "model": arg("a 16-bit HF MoE model directory, run directory, or HF Hub ID"),
    "out": _OUT,
    "method": flag("MoE expert pruning method (default: reap)", "reap", choices=("reap",)),
    "keep_ratio": flag("fraction of MoE experts to keep in (0, 1)", 0.75, "FLOAT"),
    "calibration_data": flag(
        "calibration rows file (JSONL, JSON, CSV, Parquet, TXT)", metavar="FILE"
    ),
    "calibration_mode": flag(
        "calibration mode: full or assistant-dense", "full", choices=("full", "assistant-dense")
    ),
    "calibration_mix": flag("general-domain anchor blend ratio (default: 0.3)", 0.3, "RATIO"),
    "export_anyway": _EXPORT_ANYWAY,
}
RecoverFlags = {
    "quantized": arg("quantized compressed-tensors HF checkpoint directory", metavar="QUANTIZED"),
    "against": flag("paired 16-bit reference HF model", metavar="BASE_16BIT", required=True),
    "method": flag("post-quantization recovery method (default: eora)", "eora", choices=("eora",)),
    "rank": flag("LoRA recovery adapter rank (default: 64)", 64, "INT"),
    "tikhonov": flag("Tikhonov damping lambda (default: 1e-4)", 1e-4, "FLOAT"),
    "calibration_data": flag("calibration rows file (JSONL, JSON, TXT)", metavar="FILE"),
    "max_samples": flag("maximum calibration samples (default: 64)", 64, "INT"),
    "max_seq_len": flag("max sequence length per sample (default: 1024)", 1024, "INT"),
    "export_anyway": _EXPORT_ANYWAY,
    "dry_run": flag("validate compatibility and print the recovery plan without writing", False),
    "as_json": as_json(),
    "out": flag("a new or empty output directory", metavar="DIR", required=True),
}
PruneGgufFlags = {
    "model": arg("path to an unquantized 16-bit MoE GGUF file", metavar="MODEL.gguf"),
    "prune_experts": flag(
        "routed MoE experts to keep per layer", int, "K", required=True, names=("--experts",)
    ),
}
SliceMlpFlags = {
    "model": arg("path to an unquantized 16-bit dense GGUF file", metavar="MODEL.gguf"),
    "slice_mlp": flag(
        "target MLP width: integer, JSON mapping, or JSON file path",
        metavar="W",
        required=True,
        names=("--width",),
    ),
    "allow_custom_runtime": flag("opt into transforms requiring a non-stock runtime", False),
}
_CutFlags = {
    "imatrix": flag("companion imatrix.gguf for activation-weighted ranking", metavar="FILE"),
    "max_kld": flag("max allowed mean KLD against source GGUF (default: 0.05)", float, "FLOAT"),
    "judge_data": flag(
        "held-out .txt/.json/.jsonl file for post-cut KLD judgement", metavar="FILE"
    ),
    "allow_unverified": flag("skip post-cut KLD judgement", False),
    "dry_run": _PLAN,
    "as_json": as_json(),
    "out": _GGUF_OUT,
}
TrimVocabFlags = {
    "model": arg("path to a quantized GGUF file", metavar="MODEL.gguf"),
    "trim_vocab": flag(
        "target vocabulary size ('auto' or positive integer)",
        metavar="K|auto",
        required=True,
        names=("--vocab",),
    ),
    "data": flag("optional frequency corpus file (.jsonl, .json, or .txt)", metavar="FILE"),
    "dry_run": _PLAN,
    "as_json": as_json(),
    "out": _GGUF_OUT,
}
ComposePromptsFlags = {
    "bundles": arg(
        "two or more cartridge bundle directories in exact order", metavar="BUNDLE_DIR", nargs="+"
    ),
    "out": flag("output directory for the composed cartridge_bundle", metavar="DIR", required=True),
    "max_model_len": flag("override base model context length", int, "INT"),
    "min_remaining_context": flag("minimum remaining context tokens (default: 512)", 512, "INT"),
    "base_model_fingerprint": flag("expected base_model_fingerprint SHA-256", metavar="SHA256"),
    "model_config": flag("base model directory or config.json", metavar="PATH"),
    "dry_run": flag("verify fingerprints and context budget without writing", False),
    "as_json": as_json(),
}

_ACTIONS = {
    "rotate": (
        "apply offline orthogonal weight rotation (SpinQuant R1/R2) to a 16-bit model",
        RotateFlags,
    ),
    "prune": ("apply structural MoE expert pruning (REAP) to a 16-bit MoE model", PruneFlags),
    "recover": (
        "build a training-free EoRA recovery LoRA adapter for a quantized compressed-tensors model",
        RecoverFlags,
    ),
    "prune-gguf": (
        "physically prune routed MoE experts directly on an unquantized 16-bit GGUF",
        PruneGgufFlags,
        _CutFlags,
    ),
    "slice-mlp": (
        "Wanda per-layer MLP width slicing directly on an unquantized 16-bit GGUF",
        SliceMlpFlags,
        _CutFlags,
    ),
    "trim-vocab": (
        "Rule-P/L/U vocabulary trimming on a quantized GGUF (byte-exact kept rows)",
        TrimVocabFlags,
    ),
    "compose-prompts": (
        "concatenate compatible CSPD soft-prompt cartridge bundles [P_1; ...; P_N]",
        ComposePromptsFlags,
    ),
}
_CUTS = {
    "prune_experts": ("pruned-experts.gguf", "imatrix-pruned.gguf"),
    "slice_mlp": ("sliced-mlp.gguf", "imatrix-sliced.gguf"),
}
_CHANGED = {
    "rotate": ("rotated-16bit", "SpinQuant-rotated", "--vllm FP8_DYNAMIC"),
    "prune": ("pruned-reap", "REAP-pruned MoE", "--gguf"),
}
_PLANNED = {
    "recover": ("quantized", "against", "rank", "out"),
    "compose-prompts": ("num_prefix_tokens", "insert_position", "remaining_context", "out_dir"),
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_actions(parser, "compress_command", _ACTIONS)


def _slice_spec(spec: Any) -> int | dict[int, Any]:
    asked = spec
    try:
        if isinstance(spec, str):
            path = Path(spec.strip()).expanduser()
            spec = json.loads(path.read_text(encoding="utf-8") if path.is_file() else spec)
        widths = spec if type(spec) is int else {int(k): v for k, v in spec.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        widths = 0
    if not widths or (type(widths) is int and widths < 0):
        raise ActuatorRefusal(
            f"--slice-mlp {asked!r} must be a positive width, or JSON (text or a file) that gives "
            "layer numbers their widths."
        )
    return widths


def _layer_widths(spec: int | dict[int, Any], gguf: Path) -> dict[int, Any]:
    if isinstance(spec, dict):
        return spec
    header = read_gguf_header(gguf)
    layers = moe_prune._find_layers(header, "ffn_down.weight")
    if layers:
        return dict.fromkeys(layers, spec)
    why = (
        "contains MoE expert MLP layers only; use prune-gguf for MoE"
        if moe_prune._find_layers(header, "ffn_down_exps.weight")
        else "has no dense MLP ffn_down.weight tensors to slice"
    )
    raise ActuatorRefusal(f"{gguf} {why}.", code="incompatible_block", facts={"path": str(gguf)})


def _structural_cuts(ask: Any, source: Path, final: Path, payload: Any, text: Any) -> Path:
    if text is not None:
        judge._tools_bin(
            when_missing="; run once online so Actuator can fetch them, or pass --allow-unverified."
        )
    cuts = [block for block in payload["blocks"] if block in _CUTS]
    name, matrix_name = _CUTS[cuts[-1]]
    target = final if payload["blocks"] == cuts else final.with_name(name)
    steps = payload["steps"]
    with tempfile.TemporaryDirectory(prefix=".compress-", dir=final.parent) as scratch:
        cut = source
        matrix = ask.imatrix
        for block in cuts:
            staged = Path(scratch) / _CUTS[block][0]
            beside = Path(scratch) / _CUTS[block][1]
            if block == "prune_experts":
                made: Any = moe_prune.prune_moe_experts(
                    cut,
                    staged,
                    keep_experts=int(ask.prune_experts),
                    imatrix_src=matrix,
                    imatrix_dst=matrix and beside,
                )
                detail = {
                    "original_expert_count": made.original_expert_count,
                    "kept_expert_counts": made.kept_expert_counts,
                }
            else:
                made = moe_prune.slice_mlp_widths(
                    cut,
                    staged,
                    widths=_layer_widths(ask.slice_mlp, cut),
                    allow_custom_runtime=ask.allow_custom_runtime,
                    imatrix_src=matrix,
                    imatrix_dst=matrix and beside,
                )
                detail = {"layer_widths": list(made.layer_widths)}
            steps.append(
                detail
                | {
                    "block": block,
                    "src_bytes": made.src_bytes,
                    "dst_bytes": made.dst_bytes,
                    "dst_gguf": None,
                    "imatrix_dst": None,
                    "promoted": False,
                }
            )
            cut = made.dst_gguf
            matrix = made.imatrix_dst
        log = target.with_name(f"{target.name}.judge.log")
        verdict = judge.judge_cut(
            source, cut, text, max_kld=ask.max_kld, work_dir=target.parent, log=log
        )
        verdict["promoted"] = verdict["state"] in ("ok", "unverified")
        if text is not None:
            verdict["judge_log"] = str(log)
        payload["structural_verdict"] = verdict
        if not verdict["promoted"]:
            receipt = Path(payload["receipt_path"])
            atomic_write_json(
                receipt, {**payload, "promoted": False, "artifact": None}, sort_keys=True
            )
            raise judge.refuse_cut(verdict, receipt_path=receipt, has_imatrix=matrix is not None)
        cut.replace(target)
        if matrix is not None:
            matrix = str(matrix.replace(target.with_name(matrix_name)))
        steps[-1].update(dst_gguf=str(target), imatrix_dst=matrix)
    for step in steps:
        step["promoted"] = True
    return target


def _trim(ask: Any, gguf: Path, final: Path) -> dict[str, Any]:
    texts = read_corpus_texts(ask.data, include_turns=True)
    keep = vocab_trim.resolve_trim_keep_ids(gguf, ask.trim_vocab, texts)
    made = vocab_trim.trim_gguf_vocab(gguf, final, keep, calibration_texts=texts)
    internal = ("src_gguf", "tensors_trimmed", "renumbered_token_ids")
    said = {k: v for k, v in vars(made).items() if k not in internal}
    return said | {
        "block": "trim_vocab",
        "dst_gguf": str(made.dst_gguf),
        "vocab_trim_meta": str(vocab_trim.write_vocab_trim_meta(final, ask.trim_vocab, made, keep)),
        "byte_exact_kept_weights": True,
        "drops_unused_vocab": True,
        "off_domain_note": (
            "Kept token embeddings and output rows were copied byte-for-byte with zero "
            "requantization; dropped vocabulary entries cannot be generated on off-domain text."
        ),
    }


def compress_gguf(model: str | Path, *, out: str | Path, **options: Any) -> dict[str, Any]:
    """Prune experts, slice MLP widths, and/or trim vocabulary of a GGUF file with receipt."""
    ask = taken(options | {"out": out}, PruneGgufFlags, SliceMlpFlags, TrimVocabFlags, _CutFlags)
    ask.max_kld = judge.OK_KLD if ask.max_kld is None else judge.validate_max_kld(ask.max_kld)
    ask.slice_mlp = None if ask.slice_mlp is None else _slice_spec(ask.slice_mlp)
    ask.trim_vocab = _parse_trim_spec(ask.trim_vocab)
    blocks = [name for name in (*_CUTS, "trim_vocab") if getattr(ask, name) is not None]
    if not blocks:
        raise ActuatorRefusal(
            "Select at least one GGUF compression block: prune-gguf (--experts K), "
            "slice-mlp (--width W), or trim-vocab (--vocab K|auto)."
        )
    cuts = blocks != ["trim_vocab"]
    source = Path(model).expanduser()
    final = Path(out) if Path(out).suffix.lower() == ".gguf" else Path(out) / "model.gguf"
    is_gguf = source.is_file() and source.suffix.lower() == ".gguf"
    kinds = {t.ggml_type for t in read_gguf_header(source).tensors} if is_gguf else ()
    each = ask.slice_mlp.values() if isinstance(ask.slice_mlp, dict) else [ask.slice_mlp]
    by_weight_alone = ask.imatrix is None and any(type(w) is int for w in each)
    if by_weight_alone and not ask.allow_unverified:
        raise ActuatorRefusal(
            "slice-mlp (--slice-mlp) without --imatrix ranks neurons by weight size alone, which "
            "destroys models. Pass --imatrix IMATRIX.gguf or --allow-unverified. Nothing was written.",
            facts={"flag": "--slice-mlp", "missing": "--imatrix"},
        )
    traits = compat.inspect_model_traits(source)
    asked = {n: getattr(ask, n) for n in (*blocks, "imatrix", "allow_custom_runtime")} | {
        "model": str(source.absolute())
    }
    report = compat.check(blocks, model=traits, options=asked, machine=hardware.detect())
    report.raise_if_incompatible()
    warnings = [note.message for note in report.notes]
    if by_weight_alone:
        warnings.append(
            "slice-mlp is running without --imatrix under --allow-unverified: "
            "weight-only ranking frequently destroys model outputs."
        )
    if ask.slice_mlp is not None and is_gguf:
        _layer_widths(ask.slice_mlp, source)
    text = judge.judge_text(ask.judge_data) if cuts and not ask.allow_unverified else None
    payload: dict[str, Any] = {
        "schema": "actuator.compress/v1",
        "dry_run": ask.dry_run,
        "model": str(model),
        "out": str(out),
        "blocks": blocks,
        "model_traits": {k: v for k, v in vars(traits).items() if v},
        "is_gguf": is_gguf,
        "is_quantized_input": not UNQUANTIZED_TYPES.issuperset(kinds),
        "warnings": warnings,
        "canonical_order": list(report.canonical_order),
        "compatibility": report.to_dict(),
    }
    if cuts:
        payload["structural_judge"] = {
            "mode": "bypassed" if ask.allow_unverified else "measured",
            "max_kld": ask.max_kld,
            "wreck_kld": judge.WRECK_KLD,
            "judge_text": text and text.source,
        }
    if ask.dry_run:
        return payload
    ask.imatrix = Path(ask.imatrix).expanduser() if ask.imatrix else None
    if ask.imatrix is not None and not ask.imatrix.is_file():
        raise ActuatorRefusal(
            f"--imatrix file does not exist: {ask.imatrix}. Nothing was written.",
            facts={"flag": "--imatrix", "path": str(ask.imatrix)},
        )
    final.parent.mkdir(parents=True, exist_ok=True)
    receipt = final.parent / "compress.json"
    payload.update(steps=[], receipt_path=str(receipt))
    if cuts:
        source = _structural_cuts(ask, source, final, payload, text)
    if ask.trim_vocab is not None:
        payload["steps"].append(_trim(ask, source, final))
    payload.update(promoted=True, artifact=str(final))
    atomic_write_json(receipt, payload, sort_keys=True)
    return payload


def _saved(what: str, then: str) -> None:
    print("\n".join((*labelled("Saved", [what]), *labelled("Next", [then]))))


def _transform(
    block: str, model: str | Path, out: str | Path, export_anyway: bool, options: dict[str, Any]
) -> ExportResult:
    folder = Path(out)
    check_empty_out(folder)
    source = quantize.resolve_model_source(model, export_anyway=export_anyway)
    if block == "prune" and options.get("calibration_data") is None:
        options["calibration_data"] = quantize.training_rows(source.parent)
    traits = compat.inspect_model_traits(source, allow_hub=True)
    rows = options.get("calibration_data")
    accept(
        compat.check(
            block,
            model=traits,
            options={**options, "calibration_data": rows and str(rows)},
            export_anyway=export_anyway,
            machine=hardware.detect(),
        )
    )
    if not (source / "config.json").is_file():
        raise ActuatorRefusal(
            f"{source} is not a 16-bit Hugging Face model directory, nor a run that kept one "
            "(missing config.json). Nothing was written."
        )
    if folder.exists():
        folder.rmdir()
    made = getattr(quantize, block)(source, folder, **options)
    kind, what, then = _CHANGED[block]
    _saved(f"{made.path} (16-bit {what})", f"actuator export {made.path} {then} --out <dir>")
    return ExportResult(folder, kind, made.files, made.digest)


def compress_rotate(
    model: str | Path, *, out: str | Path, export_anyway: bool = False, **options: Any
) -> ExportResult:
    return _transform("rotate", model, out, export_anyway, options)


def compress_prune(
    model: str | Path, *, out: str | Path, export_anyway: bool = False, **options: Any
) -> ExportResult:
    return _transform("prune", model, out, export_anyway, options)


def _compose_prompts(*, bundles: list[str], out: str, **options: Any) -> dict[str, Any]:
    from actuator.compress.soft_prompt import compose_soft_prompts

    options["expected_base_model_fingerprint"] = options.pop("base_model_fingerprint")
    return compose_soft_prompts(bundles, out, **options)


_DOES = {
    "rotate": compress_rotate,
    "prune": compress_prune,
    "recover": recover_eora,
    "compose-prompts": _compose_prompts,
}


def run(args: argparse.Namespace) -> int:
    command = args.compress_command
    asked = given(args, *_ACTIONS[command][1:])
    quiet = asked.pop("as_json", False)
    source = [asked.pop(name) for name in ("model", "quantized") if name in asked]
    with stops_on_sigterm():
        done = _DOES.get(command, compress_gguf)(*source, **asked)
    if quiet:
        show(done, as_json=True)
    elif isinstance(done, dict):
        for warning in done.get("warnings", ()):
            print(f"  warning: {warning}", file=sys.stderr)
        if done.get("dry_run"):
            show(done, *_PLANNED.get(command, ("model", "canonical_order", "out")))
            print(f"  {command} dry-run: nothing was written to disk.")
        elif command == "recover":
            _saved(
                f"{done['adapter_path']} (EoRA rank={done['rank']}, {done['layers_recovered']} layers)",
                str(done.get("vllm_example") or ""),
            )
        elif command == "compose-prompts":
            _saved(
                f"{done['out_dir']} ({done['num_prefix_tokens']} prefix tokens, "
                f"{len(done['components'])} experts, insert_position={done['insert_position']})",
                "actuator.load_cartridge(out_dir).prepare_inputs_embeds(model, ids)",
            )
        else:
            show(done, "model", "artifact", "blocks", "receipt_path")
            verdict = done.get("structural_verdict")
            if verdict:
                print(f"  structural judge ({verdict['state']}): {verdict['summary']}")
    return 0
