"""``actuator export`` and ``actuator push``: export trained artifacts or upload to Hub."""

from __future__ import annotations

import dataclasses
import os
import shutil
from pathlib import Path
from typing import Any

from actuator import engine
from actuator.actuators import quantize
from actuator.actuators.export import ExportRefused, export_backend_native
from actuator.actuators.quantize import EXPORT_LOG
from actuator.audit.receipt import read_receipt
from actuator.cli._render import labelled
from actuator.cli.commands.export_helpers import (
    NOT_A_MODEL,
    Source,
    accept,
    check_empty_out,
    export_delivery,
    export_kernel_kit_cli,
    is_bundle_dir,
    is_harness_patch_dir,
    refuse,
    run_export_sibling,
)
from actuator.cli.declare import flags_of
from actuator.cli.export_flags import ExportFlags
from actuator.compress._gguf_contracts import read_gguf_base_manifest
from actuator.errors import ActuatorRefusal
from actuator.recipes import compat, hardware
from actuator.recipes.pipeline import export_peft_adapter_to_lora_gguf
from actuator.runtime._process import stops_on_sigterm
from actuator.runtime.llama_server import format_llama_server_command

_MODELS = ("gguf", "merged", "torchao", "vllm", "mlx")
_CALIBRATES = ("calibration_data", "calibration_mode", "calibration_mix")
_ALSO = {
    "gguf": ("kv_quant", "no_judge", "ollama_replace", *_CALIBRATES),
    "vllm": ("kv_quant", *_CALIBRATES),
    "mlx": _CALIBRATES,
}
_FLAGS = flags_of(ExportFlags)
_GOES_WITH = {dest: (item.group,) for dest, item in _FLAGS.items() if item.group} | {
    "kv_quant": ("gguf", "vllm"),
    "ollama_replace": ("ollama",),
    "acl_scope": ("bundle", "harness_patch"),
}
_BUDGETS = {
    "target_vram": "<= {target_vram}",
    "max_kld": "KLD <= {max_kld:g}",
    "allocation": "allocation mask",
}
_WHOLE = {
    "merged": (
        "your merged Hugging Face model",
        "AutoModelForCausalLM.from_pretrained({out!r}) loads it",
    ),
    "torchao": (
        "your model, quantized to {scheme} by torchao",
        "AutoModelForCausalLM.from_pretrained({out!r}) or vllm serve {out}",
    ),
    "vllm": ("your model, quantized to {scheme} for vLLM", "vllm serve {out}"),
    "mlx": (
        "your model for MLX ({mlx_method}, {bits})",
        "mlx_lm.generate --model {out} --prompt 'Hello' (or LM Studio)",
    ),
}


def _given(args: Any, dest: str) -> bool:
    default = _FLAGS[dest].options.get("default") if dest in _FLAGS else None
    return getattr(args, dest) not in (default, None, False)


def _cpu_moe(raw: Any) -> str | int | None:
    text = str(raw if raw is not None else "").strip().lower()
    if text in ("", "auto") or text.isdigit():
        return int(text) if text.isdigit() else text or None
    raise refuse(f"--cpu-moe must be 'auto' or a non-negative integer, got {raw!r}.")


def _refuse_misplaced_flags(args: Any) -> None:
    def named(*dests: str) -> str:
        return " or ".join(f"--{d.replace('_', '-')}" for d in dests)

    for dest, chosen in _GOES_WITH.items():
        if _given(args, dest) and not any(_given(args, name) for name in chosen):
            raise refuse(f"{named(dest)} goes with {named(*chosen)}. Leave it out, or add one.")
    if args.calibration_mode == "assistant-only" and not args.gguf:
        raise refuse("--calibration-mode assistant-only goes with --gguf.")
    sized = [named(d) for d in ("target_vram", "max_kld") if _given(args, d)]
    if args.quant and sized:
        raise refuse(
            f"--quant cannot be combined with {sized[0]}, which chooses the quantization itself; "
            "leave out one of them.",
            code="compat_conflict",
            facts={"flags": ["--quant", sized[0]]},
        )


def _refuse_blended(run: Path | None, model: Path) -> None:
    if run is not None and (run / "receipt.json").is_file():
        if any(step.get("name") == "merge back" for step in read_receipt(run).get("flow", [])):
            raise refuse(
                "This run blended its trained model back toward the original (transform.merge_back), "
                "so an adapter alone is not the model its gate judged and none was kept. Export the "
                f"whole model instead: actuator export {model} --gguf --out <dir>."
            )


def _find_model(args: Any, given: Path) -> Path:
    as_adapter = args.adapter or args.lora_gguf
    sibling = run_export_sibling(given)
    if sibling is not None:
        if as_adapter and quantize.is_adapter(sibling):
            return sibling
        raise ActuatorRefusal(f"{given} does not exist; this run saved {sibling}. Pass that.")
    if is_bundle_dir(given) and quantize.is_adapter(given / "adapter"):
        return given / "adapter"
    model = quantize.resolve_model_source(given, export_anyway=True)
    holds = any((model / name).is_file() for name in ("config.json", "adapter_config.json"))
    run = next((at for at in (given, given.parent) if (at / "receipt.json").is_file()), None)
    if as_adapter and run and not quantize.is_adapter(given) and (run == given or holds):
        _refuse_blended(run, given)
        chosen = quantize.select_run_adapter(run)
        if chosen is not None:
            return chosen
        raise refuse(
            f"The run in {run} kept no LoRA adapter (a full fine-tune or a merged-only run "
            "does not). Export its model: --gguf, --torchao, --vllm or --mlx."
        )
    if holds:
        return model
    if any(map(is_harness_patch_dir, (given, given / "harness_patch"))):
        raise refuse(
            f"{given} holds a harness patch, not a model: use --harness-patch or --bundle."
        )
    if run == given or any((given / n).is_file() for n in ("gates.json", "refused.txt")):
        raise refuse(f"{given} kept no model: `actuator explain {given}` says how it ended.")
    raise refuse(f"{given} {NOT_A_MODEL}")


def _source(args: Any, model: Path) -> Source:
    anyway = args.export_anyway
    where = model.expanduser().absolute()
    is_lora = quantize.is_adapter(model)
    if is_lora:
        kept = quantize.run_adapter(model, export_anyway=anyway)
        if kept is None and (where.parent / "receipt.json").is_file():
            raise refuse(f"{where} has no verified digest in {where.parent}'s receipt.")
    else:
        kept = quantize.run_export_with_state(model, export_anyway=anyway)
        if kept is None:
            held = quantize.held_back_by(where)
            if held is not None:
                quantize.refuse_held(held, where, export_anyway=anyway)
                kept = (held, model, True)
    run, found, blocked = kept or (None, model, False)
    if anyway and not blocked:
        raise refuse(
            "--export-anyway exports a model a run's gate blocked (that run's "
            f"export-native.scoring or adapter), and {model} is not one. Leave it out."
        )
    return Source(found if is_lora else model, run, is_lora, blocked)


def _asked(args: Any) -> tuple[str, dict[str, Any]]:
    form = next(name for name in (*_MODELS, "adapter", "lora_gguf") if _given(args, name))
    also = _ALSO.get(form, ())
    options = {n: getattr(args, n) for n, item in _FLAGS.items() if item.group == form or n in also}
    if form in ("vllm", "torchao"):
        options["scheme"] = getattr(args, form)
    if form == "gguf":
        options |= {"imatrix": args.imatrix or None, "cpu_moe": _cpu_moe(args.cpu_moe)}
    return form, options


@stops_on_sigterm()
def export(args: Any) -> int:
    """Export ARTIFACT in the requested format into ``--out``."""
    _refuse_misplaced_flags(args)
    raw = str(args.artifact)
    is_hub = quantize.is_hub_repo_id(raw)
    given = Path(raw) if is_hub else Path(raw).expanduser()
    if args.bundle or args.harness_patch:
        return export_delivery(args, given, "harness_patch" if args.harness_patch else "bundle")
    if args.kernel_kit or args.export_format:
        return export_kernel_kit_cli(args, given)
    form, options = _asked(args)
    out = Path(args.out)
    check_empty_out(out)
    source = None if is_hub else _source(args, _find_model(args, given))
    if form == "torchao" and not args.torchao and source and source.run:
        options["scheme"] = quantize.qat_scheme(source.run)
    if form not in ("merged", "adapter"):
        traits = compat.inspect_model_traits(str(source.model) if source else raw, allow_hub=True)
        if traits.artifact_kind == "adapter" and form != "lora_gguf":
            traits = dataclasses.replace(traits, artifact_kind="merged")
        if form == "gguf":
            options = quantize.with_auto_mmproj(traits, options)
        row_opts = {
            k: str(getattr(args, k)) for k in ("calibration_data", "eval_data") if getattr(args, k)
        }
        accept(
            compat.check(
                f"export_{form}",
                model=traits,
                options=options | row_opts,
                machine=hardware.detect(),
                export_anyway=args.export_anyway,
            )
        )
    source = source or _source(args, quantize.resolve_model_source(raw))
    if form == "adapter":
        return _export_adapter(args, source, out)
    if form == "lora_gguf":
        return _export_lora_gguf(args, source, out)
    return _export_model(args, source, out, form, options)


def _export_model(args: Any, source: Source, out: Path, form: str, options: dict[str, Any]) -> int:
    asked = [text for name, text in _BUDGETS.items() if getattr(args, name) is not None]
    budget = asked[0].format(**vars(args)) if asked else ""
    place = Path(os.path.abspath(out))
    log = None
    making = None
    if form == "gguf" and not args.verbose:
        log = place.with_name(f"{place.name}{EXPORT_LOG}")
        kinds = quantize.gguf_types(args.quant)
        count = "a GGUF file" if len(kinds) == 1 else f"{len(kinds)} GGUF files"
        said = (
            f"dynamic GGUF ({budget}) of {source.model}"
            if budget
            else f"{count} of {source.model} ({', '.join(kinds)})"
        )
        making = labelled("Making", [f"{said}, for Ollama and LM Studio, in {out}"])[0]
    ctx = quantize.ExportContext(
        source.model,
        source.run,
        export_anyway=args.export_anyway,
        log=log,
        making=making,
        verbose=args.verbose,
    )
    try:
        made = quantize.run({**options, "format": form}, out, ctx=ctx)
    finally:
        if out.is_dir() and any(out.iterdir()):
            source.record_blocked(out)
    if form != "gguf":
        bits = made.settings.get("q_bits")
        about = {
            "out": str(out),
            "bits": f"{bits}-bit" if bits else "not quantized",
        } | made.settings
        what, then = (text.format(**about) for text in _WHOLE[form])
        return source.exported(args, [(made.files[0][1], what)], [then])
    files = [
        (
            art,
            "multimodal vision projector (mmproj, f16)"
            if kind == "mmproj"
            else f"your model, {f'mixed-precision, {budget}' if budget else kind}",
        )
        for kind, art, _ in made.files
    ]
    mmproj = next((art for kind, art, _ in made.files if kind == "mmproj"), None)
    text_files = [(k, a, mf) for k, a, mf in made.files if k != "mmproj"]
    beside = {str(mf): "what Ollama reads to add it" for _, _, mf in text_files if mf} | {
        str(out / "allocation-mask.json"): "the portable dynamic mixed-precision allocation mask",
        str(out / "quantized.json"): "how each smaller file compares with the full-size model",
        str(log): "the tools' own output",
    }
    then = [f"ollama run {n}" for n in made.ollama] or [
        f"ollama create NAME -f {mf}   (choose any NAME; or open {art.path} in LM Studio)"
        for _, art, mf in text_files
        if mf
    ]
    if mmproj and text_files:
        p = text_files[0][1].path
        then = [
            f"{b} -m {p} --mmproj {mmproj.path}" for b in ("llama-mtmd-cli", "llama-server")
        ] + then
    return source.exported(args, files, then, beside=beside, added=made.ollama)


def _export_adapter(args: Any, source: Source, out: Path) -> int:
    if not source.is_lora:
        raise refuse(
            f"--adapter copies a LoRA adapter, and {source.model} is neither one nor a run's "
            "export. Give a run directory, or an adapter directory."
        )
    _refuse_blended(source.run, source.model)
    if out.exists():
        out.rmdir()
    made = export_backend_native(source.model, out, exporter=shutil.copytree)
    what = "the LoRA adapter"
    then = f"PeftModel.from_pretrained(original_model, {str(out)!r})"
    if source.run is not None and quantize.adapter_takes_template(source.run, source.model):
        what += " (clone this run's chat template first)"
        then = f"trl.clone_chat_template(original_model, tok, {str(out)!r}); {then}"
    return source.exported(args, [(made, what)], [then])


def _export_lora_gguf(args: Any, source: Source, out: Path) -> int:
    adapter = source.model
    if not source.is_lora:
        raise refuse(
            f"--lora-gguf converts a PEFT LoRA adapter, and {adapter} is not one (no "
            "adapter_config.json). Give a LoRA run's directory, or an adapter directory."
        )
    dtype = args.lora_dtype or "q8_0"
    out.mkdir(parents=True, exist_ok=True)
    try:
        made = export_peft_adapter_to_lora_gguf(
            adapter, out / "adapter.gguf", base_gguf=args.base_gguf, lora_dtype=dtype
        )
    except ExportRefused as exc:
        raise refuse(f"{exc}.") from exc
    base = args.base_gguf
    if not base:
        manifest = read_gguf_base_manifest(adapter)
        if manifest is not None:
            base = next(iter(manifest.base_gguf_paths or ()), manifest.base_gguf_file)
    then = format_llama_server_command(
        str(base or "<base-model.gguf>"), context=None, lora_gguf=made.path
    )
    return source.exported(args, [(made, f"LoRA adapter for llama.cpp ({dtype})")], [then])


def push(args: Any) -> int:
    """Upload ARTIFACT to Hub ``--repo``, private unless ``--public``."""
    given = Path(args.artifact)
    sibling = run_export_sibling(given)
    if sibling is not None:
        raise ActuatorRefusal(f"{given} does not exist; this run saved {sibling}. Pass that.")
    try:
        from actuator.actuators.hub import push as upload

        url = upload(
            args.artifact, args.repo, private=not args.public, export_anyway=args.export_anyway
        )
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("huggingface_hub"):
            raise
        raise engine.missing(
            f"actuator push needs the [trl] extra ({exc.name} is not installed)"
        ) from exc
    print(f"  pushed to {url}")
    return 0
