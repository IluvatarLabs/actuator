"""The Python SDK: direct calls into the canonical CLI/pipeline/door implementations."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import math
import os
import re
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from actuator import ExportResult, RunResult, Verdict
from actuator.actuators.quantize import kept_model
from actuator.audit.shipgate import evaluate_harness_ship_gate
from actuator.cli import artifact as artifact_cli
from actuator.cli.chat import ORIGINAL, open_chat
from actuator.cli.commands import find_recipe, read_recipe
from actuator.cli.commands.parser import names_of, options as options_of
from actuator.cli.commands.run import cmd_run
from actuator.cli.commands.train import run_train
from actuator.cli.declare import flags_of
from actuator.cli.export_flags import ExportFormatFlags
from actuator.doors import abliterate_cli, convert_cli, data_file, merge_cli, new_out
from actuator.doors.adapters import compose
from actuator.doors.convert import plan_conversion
from actuator.errors import ActuatorRefusal
from actuator.eval.judge import measure_model
from actuator.harness.contracts import reasoning_control, reasoning_setting
from actuator.io.atomic import atomic_write_json, read_json
from actuator.recipes import compat, pipeline, stages
from actuator.recipes.contracts import MLX_FIXED_MODES
from actuator.recipes.hardware.detect import Machine
from actuator.recipes.named import LENGTHS
from actuator.recipes.registry import find_block
from actuator.recipes.schema import ApplianceRecipe, load_recipe_or_pipeline, put
from actuator.recipes.schema.options import accepted
from actuator.recipes.schema.places import former

_BUNDLES = ("decision_bundle", "router_bundle", "bundle", "harness_patch")
_DRY_RUN = Verdict(status="dry_run", summary="Read-only dry run; nothing was trained.")
_HARNESS_OPTIONS = (
    "base_rollouts",
    "candidate_rollouts",
    "effort_frontier_arms",
    "rollout_runner",
    "harness_patch",
)


def find_artifact(out_dir: Path, receipt: Mapping[str, Any] | None = None) -> Path | None:
    """Resolve the trained model artifact from a run folder or its receipt."""
    receipt = receipt or read_json(out_dir / "receipt.json") or {}
    exported = (receipt.get("export") or {}).get("path")
    if exported and Path(exported).exists():
        return Path(exported)
    bundle = next((out_dir / n for n in _BUNDLES if (out_dir / n).is_dir()), None)
    if bundle is not None:
        return bundle
    kept = kept_model(out_dir)
    return kept and kept[0]


def _ended(
    code: int, folder: str | Path | None, *, recipe: str | None = None, judged: str = "."
) -> RunResult:
    out = Path(folder or "runs")
    receipt = read_json(out / judged / "receipt.json") or read_json(out / "receipt.json")
    return RunResult(out, code, Verdict.from_receipt(receipt), find_artifact(out), recipe, receipt)


def _control(config: Any) -> dict[str, Any] | None:
    if config is None or isinstance(config, Mapping):
        return config and dict(config)
    if hasattr(config, "model_dump"):
        return config.model_dump(exclude_unset=True)
    raise TypeError(f"control must be a ControlConfig, dict, or None; got {type(config).__name__}")


def train(
    data: str | Path | Sequence[str | Path] | None = None,
    *,
    model: str | None = None,
    preset: str = "balanced",
    eval_mode: str = "fast",
    export_mode: str | None = None,
    out: str | Path | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    **options: Any,
) -> RunResult:
    """Compile data and settings into a recipe, train it, and return its Verdict."""
    control = _control(options.pop("control", None))
    args = options_of(
        "train",
        data=data,
        model=model,
        recipes=[preset] if preset else [],
        eval=eval_mode,
        export=export_mode,
        out=out,
        overwrite=overwrite,
        dry_run=dry_run or options.get("plan"),
        **options,
    )
    args.control = control
    if args.dry_run:
        preview: dict[str, Any] = {}
        with contextlib.redirect_stdout(io.StringIO()):
            code = run_train(args, preview)
        return RunResult(Path(preview["out"]), code, _DRY_RUN, recipe=preview["recipe"])
    code = run_train(args)
    folder = Path(args.claimed or args.out)
    written = folder / "recipe.yaml"
    return _ended(code, folder, recipe=written.read_text("utf-8") if written.is_file() else None)


def _by_place(overrides: Mapping[str, Any], above: str = "") -> Iterator[tuple[str, Any]]:
    for name, value in overrides.items():
        if isinstance(value, Mapping) and value:
            yield from _by_place(value, f"{above}{name}.")
        else:
            yield f"{above}{name}", value


def _recipe_with(
    recipe: Any, overrides: Mapping[str, Any]
) -> tuple[str, tuple[str, ...], dict[str, tuple[str, ...]]]:
    loaded = load_recipe_or_pipeline(
        find_recipe(recipe) if isinstance(recipe, (str, Path)) else recipe
    )
    changes = dict(_by_place(overrides))
    notes: list[str] = []
    step_notes: dict[str, tuple[str, ...]] = {}
    if isinstance(loaded, ApplianceRecipe):
        notes.extend(loaded.notes)
        moved = former(loaded.transform.kind)
        mapped: dict[str, Any] = {}
        for p, v in changes.items():
            target = moved.get(p, p)
            if p in moved and target != p:
                notes.append(f"`{p}` is `{target}` now.")
            mapped[target] = v
        changes = mapped
        for length, other in (LENGTHS, LENGTHS[::-1]):
            if length in changes:
                changes.setdefault(other, None)
        doc = loaded.having(changes).model_dump(exclude_none=True, exclude_unset=True)
    else:
        step_notes = {step.id: step.notes for step in loaded.steps if step.notes}
        doc = loaded.model_dump(exclude={"source"}, exclude_none=True, exclude_unset=True)
        for path, value in changes.items():
            put(doc, path, value)
    text = yaml.safe_dump(json.loads(json.dumps(doc, default=str)), sort_keys=False)
    return text, tuple(dict.fromkeys(notes)), step_notes


def run(
    recipe: str | Path | Mapping[str, Any] | Any,
    *,
    out: str | Path | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    eval_mode: str | None = None,
    strict_gate: bool | None = None,
    export_mode: str | None = None,
    verbose: bool = False,
    **overrides: Any,
) -> RunResult:
    """Execute a recipe file, catalog id, mapping, or recipe object."""
    flags = names_of("run") - {"model", "recipe"}
    sections = {k for k, v in overrides.items() if isinstance(v, Mapping)}
    typed = {k: overrides.pop(k) for k in flags & {*overrides} - sections}
    args = options_of(
        "run",
        out=out,
        overwrite=overwrite,
        dry_run=dry_run,
        eval=eval_mode,
        strict_gate=strict_gate,
        export=export_mode,
        verbose=verbose,
        **typed,
    )
    with tempfile.TemporaryDirectory(prefix="actuator-sdk-") as scratch:
        args.recipe = str(recipe)
        carried_notes: tuple[str, ...] = ()
        carried_step_notes: dict[str, tuple[str, ...]] = {}
        if overrides or not isinstance(recipe, (str, Path)):
            args.recipe = str(Path(scratch) / "recipe.yaml")
            text, carried_notes, carried_step_notes = _recipe_with(recipe, overrides)
            Path(args.recipe).write_text(text, encoding="utf-8")
        if carried_notes:
            args._carried_notes = carried_notes
        if carried_step_notes:
            args._carried_step_notes = carried_step_notes
        if dry_run:
            with contextlib.redirect_stdout(io.StringIO()) as shown:
                code = cmd_run(args)
            return RunResult(Path(out or "runs/dry-run"), code, _DRY_RUN, recipe=shown.getvalue())
        code = cmd_run(args)
        return _ended(code, args.claimed or out, recipe=Path(args.recipe).read_text("utf-8"))


def run_pipeline(
    recipe: str | Path | Mapping[str, Any] | Any,
    *,
    out: str | Path,
    model: str | Path | None = None,
    calibration_data: str | Path | None = None,
    eval_data: str | Path | None = None,
    export_anyway: bool = False,
    dry_run: bool = False,
    resume: bool = False,
    allow_hub: bool | None = None,
    **options: Any,
) -> Any:
    """Run, preview, or resume a multi-step pipeline recipe."""
    unknown = options.keys() - {"overwrite", "verbose"}
    if unknown:
        raise TypeError(f"run_pipeline() got an unexpected keyword argument {min(unknown)!r}")
    loaded = stages.load_pipeline_document(
        find_recipe(recipe) if isinstance(recipe, (str, Path)) else recipe
    )
    if model is not None:
        loaded = loaded.model_copy(update={"model": str(model)})
    return pipeline.run_steps_pipeline(
        loaded,
        out_dir=out,
        calibration_data=calibration_data,
        eval_data=eval_data,
        export_anyway=export_anyway,
        dry_run=dry_run,
        resume=resume,
        allow_hub=allow_hub,
        **options,
    )


def chat_with_run(
    run_res: RunResult,
    prompt: str | Sequence[Mapping[str, Any]],
    *,
    compare: str | bool | None = None,
    **settings: Any,
) -> str | dict[str, Any]:
    model = run_res.artifact or find_artifact(run_res.out_dir)
    if model is None:
        raise ActuatorRefusal(
            f"No trained model artifact found under {run_res.out_dir}; cannot start chat."
        )
    beside = ORIGINAL if compare is True else compare or None
    _, answer, name, other = open_chat(model, beside, **settings)
    given = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    messages = [dict(m) for m in given]
    reply = str(answer(messages).get("content", ""))
    if other is None:
        return reply
    return {
        "model": reply,
        "compared": {"model": name, "content": str(other(messages).get("content", ""))},
    }


def _evaluate_in_harness(args: Any, given: Mapping[str, Any]) -> Verdict:
    args.k_attempts = 3 if args.k_attempts is None else args.k_attempts
    handed = [given["base_rollouts"], given["candidate_rollouts"]]
    arms = given["effort_frontier_arms"]
    played = any(r is not None for r in handed)
    unread = ("evals", "device", "dtype", "batch_size", *(("llm_url", "data") if played else ()))
    found = [f"{n} is not read" for n in unread if getattr(args, n) not in (None, [])]
    if played and None in handed:
        found.append("base_rollouts and candidate_rollouts go together")
    if played and args.effort_frontier != "off" and not arms:
        found.append("effort_frontier needs the effort arms' rollouts (effort_frontier_arms) too")
    if arms is not None and not played:
        found.append("effort_frontier_arms go with rollouts handed in; pass effort_frontier='full'")
    if args.k_attempts < 1:
        found.append(f"k_attempts must be 1 or more, got {args.k_attempts}")
    if found:
        how = "on the rollouts handed in" if played else "on data=harbor:<owner/repo>"
        raise ActuatorRefusal(
            f"With harness={args.harness!r} a model is judged {how}: {'; '.join(found)}. Nothing was judged."
        )
    if handed[0] is None:
        from actuator.eval.cli import judge_in_harness

        out = args.out or tempfile.mkdtemp(prefix="actuator-harness-eval-")
        keys = (
            "against",
            "harness",
            "k_attempts",
            "effort_frontier",
            "reasoning_effort",
            "llm_url",
            "strict_gate",
        )
        try:
            report, gate, _, _ = judge_in_harness(
                args.artifact,
                dataset=args.data,
                out=out,
                harness_patch=given["harness_patch"],
                bridge=given["rollout_runner"],
                **{n: getattr(args, n) for n in keys},
            )
        finally:
            if not args.out:
                with contextlib.suppress(OSError):
                    os.rmdir(out)
    else:
        from actuator.eval.harness_verdict import evaluate_harness_verdict, read_trained_reasoning

        out = args.out and new_out(args.out)
        report = evaluate_harness_verdict(
            *map(list, handed),
            k_attempts=args.k_attempts,
            effort_frontier_arms=arms and dict(arms),
            trained_reasoning=read_trained_reasoning(args.artifact),
            evaluated_reasoning=reasoning_setting(reasoning_control(args.reasoning_effort)),
        )
        if out:
            atomic_write_json(out / "harness_verdict.json", report.to_dict())
        gate = evaluate_harness_ship_gate(report, strict=args.strict_gate)
    p_val = "n/a" if report.p_value is None else f"{report.p_value:.4g}"
    warn = f". Warning: {report.reasoning_warning}" if report.reasoning_warning else ""
    summary = (
        f"Harness ({args.harness}) {report.verdict}: avg@{report.k_attempts} "
        f"{report.base_avg_at_k:.3f} -> {report.candidate_avg_at_k:.3f} "
        f"(delta {report.delta_avg_at_k:+.3f}, p={p_val}){warn}"
    )
    return Verdict(
        status=report.verdict,
        certified=gate.certified,
        blocks_export=gate.blocks_export,
        summary=summary,
        raw={**report.to_dict(), "ship_gate": gate.as_dict()},
    )


def evaluate(
    model: str | Path,
    data: str | Path | None = None,
    *,
    against: str | Path | None = None,
    evals: Sequence[str] | str | None = None,
    out: str | Path | None = None,
    strict_gate: bool = False,
    harness: str | None = None,
    **options: Any,
) -> Verdict | dict[str, Any]:
    """Score a model, compare it against another, or judge both in an agent harness."""
    only_here = {n: options.pop(n, None) for n in _HARNESS_OPTIONS}
    effort = options.pop("effort_frontier", None)
    if isinstance(effort, Mapping):
        only_here["effort_frontier_arms"] = only_here["effort_frontier_arms"] or effort
        effort = None
    placed = {n: options.pop(n, None) for n in ("device", "dtype")}
    args = options_of(
        "eval",
        artifact=str(model),
        data=data,
        against=against,
        evals=evals,
        out=out,
        strict_gate=strict_gate,
        harness=harness,
        effort_frontier="full" if effort is True else effort or None,
        **options,
    )
    vars(args).update(placed)
    args.evals = [n.strip() for n in ",".join(args.evals).split(",") if n.strip()]
    if harness is not None:
        return _evaluate_in_harness(args, only_here)
    if args.reasoning_effort is not None:
        raise ActuatorRefusal(
            "reasoning_effort goes with harness=NAME: it sets the reasoning setting harness "
            "rollouts are judged at. Leave it out, or pass harness=NAME. Nothing was judged."
        )
    if evals is None and not args.redteam and args.redteam_pack is None:
        args.evals = ["heldout" if data is not None else "format-invariants"]
    measured = {
        "model": args.artifact,
        "evals": args.evals,
        "data": args.data,
        **placed,
        "batch_size": args.batch_size,
        "kv_cache": args.kv_cache,
    }
    plain = vars(options_of("eval", strict_gate=strict_gate))
    asked = {k for k, v in vars(args).items() if v != plain[k]}
    if asked <= {"artifact", *measured} and {"safety", "epistemic"}.isdisjoint(args.evals):
        return measure_model(**measured)
    from actuator.eval import cli as eval_cli

    args.out = args.out or tempfile.mkdtemp(prefix="actuator-eval-")
    with contextlib.redirect_stdout(io.StringIO()):
        eval_cli.run(args)
    return Verdict.from_receipt(read_json(Path(args.out) / "receipt.json"))


def export(artifact: str | Path, *, out: str | Path, **options: Any) -> ExportResult:
    """Export a model in GGUF or the requested format."""
    gguf = options.pop("gguf", None)
    if isinstance(gguf, str) and options.get("quant") is None:
        options["quant"] = gguf.strip() or None
    args = options_of("export", artifact=str(artifact), out=out, gguf=bool(gguf), **options)
    kind = next(
        (n for n in flags_of(ExportFormatFlags) if getattr(args, n) not in (None, False)), "gguf"
    )
    args.gguf = kind == "gguf"
    code = artifact_cli.export(args)
    folder = Path(out)
    files = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())
    return ExportResult(
        folder,
        "kernel-kit" if kind in ("kernel_kit", "export_format") else kind,
        tuple(files),
        exit_code=code,
    )


def convert(
    model: str | Path,
    *,
    out: str | Path,
    preset: str = "standard",
    dry_run: bool = False,
    **options: Any,
) -> dict[str, Any]:
    """Convert a dense transformer to a Gated DeltaNet hybrid, or plan it."""
    if None not in (options.get("full_attn_layers"), options.get("full_attn_ratio")):
        raise ActuatorRefusal("convert takes full_attn_ratio or full_attn_layers, not both.")
    for name in ("dtype", "device"):
        if options.get(name) == "auto":
            options[name] = None
    args = options_of(
        "convert",
        model=str(model),
        out=out,
        preset=preset,
        dry_run=dry_run,
        distill_data=options.pop("web_data", None),
        data=data_file(options.pop("eval_data", None)),
        **options,
    )
    if dry_run:
        plan = plan_conversion(convert_cli._config_from_args(args, Path(out), args.data))
        convert_cli._leak_check(args, args.data)
        return plan
    code = convert_cli.run(args)
    folder = Path(args.out)
    gates = read_json(folder / "gates.json") or {}
    return {
        "out": str(folder),
        "model_dir": str(folder / "model"),
        "exit_code": code,
        "blocked": list(gates.get("blocked") or []),
        "gates": gates,
        "manifest": read_json(folder / "convert_manifest.json") or {},
    }


def merge(
    config: str | Path | None = None,
    *,
    out: str | Path,
    data: str | Path | None = None,
    mode: str | None = None,
    adapters: Sequence[str | Path] | None = None,
    weights: Sequence[float] | float | None = None,
    **options: Any,
) -> RunResult:
    """Merge models via mergekit YAML or compose LoRA adapters."""
    chosen = (mode or "").strip().lower() or ("mergekit" if adapters is None else "lora_soup")
    if chosen == "mergekit" and config is not None:
        return _ended(
            merge_cli.run(options_of("merge", config=config, out=out, data=data, **options)),
            out,
            judged="against-1",
        )
    if chosen not in ("lora_soup", "super_adapter") or not adapters:
        raise ActuatorRefusal(
            "merge takes a mergekit YAML, or adapters=[...] with mode='lora_soup' (the default) or "
            f"'super_adapter'; got mode={mode!r}, config={config!r}, adapters={adapters!r}."
        )
    made = compose(adapters, out_dir=out, mode=chosen, weights=weights, **options)
    summary = (
        f"Composed {len(adapters)} adapters via {chosen} (effective_rank="
        f"{made.get('effective_rank')}, acl_scope={made.get('acl_scope')})."
    )
    return RunResult(
        Path(out), 0, Verdict("not_evaluated", summary=summary, raw=made), Path(out), receipt=made
    )


def abliterate(
    model: str | Path,
    *,
    out: str | Path,
    data: str | Path | None = None,
    biproject: bool = True,
    norm_preserve: bool = True,
    **options: Any,
) -> RunResult:
    args = options_of(
        "abliterate",
        model=model,
        out=out,
        data=data,
        no_biproject=not biproject,
        no_norm_preserve=not norm_preserve,
        **options,
    )
    return _ended(abliterate_cli.run(args), out, judged="against-1")


def steer(model: str | Path, *, out: str | Path, **options: Any) -> dict[str, Any]:
    from actuator.surgery.run import run_steer

    return run_steer(model, out, **options)


_HOST_CC: dict[str, tuple[int, int]] = {
    "cuda_volta": (7, 0),
    "volta": (7, 0),
    "cuda_turing": (7, 5),
    "turing": (7, 5),
    "cuda_ampere": (8, 0),
    "ampere": (8, 0),
    "cuda_ada": (8, 9),
    "ada": (8, 9),
    "cuda_hopper": (9, 0),
    "hopper": (9, 0),
    "cuda_blackwell": (10, 0),
    "blackwell": (10, 0),
}
_APPLE_HOST_KINDS = frozenset({"mps", "darwin_arm64", "mlx", "apple", "apple_silicon"})
_SM_RE = re.compile(r"^(?:sm_?|cc_?)?(\d{1,2})\.?(\d)$", re.IGNORECASE)
_SM_COMPACT_RE = re.compile(r"^(?:sm_?)?(\d{2,3})$", re.IGNORECASE)
_MLX_BITS_RE = re.compile(r"^q?(\d+)(?:bit)?$", re.IGNORECASE)


def _parse_cc(raw_cc: Any) -> tuple[int, int] | None:
    if raw_cc is None or isinstance(raw_cc, bool):
        return None
    if isinstance(raw_cc, (tuple, list)) and len(raw_cc) == 2:
        try:
            return (int(raw_cc[0]), int(raw_cc[1]))
        except (TypeError, ValueError):
            return None
    if isinstance(raw_cc, int):
        return (raw_cc // 10, raw_cc % 10) if raw_cc >= 10 else (raw_cc, 0)
    if isinstance(raw_cc, float) and math.isfinite(raw_cc):
        maj_s, _, min_s = f"{raw_cc:.1f}".partition(".")
        return (int(maj_s), int(min_s))
    if isinstance(raw_cc, str):
        text = raw_cc.strip()
        hit = _SM_RE.fullmatch(text)
        if hit:
            return (int(hit.group(1)), int(hit.group(2)))
        compact = _SM_COMPACT_RE.fullmatch(text)
        if compact:
            val = int(compact.group(1))
            return (val // 10, val % 10)
    return None


def _compat_machine(
    hardware: Any, host_kind: Any, raw_traits: Any = None, context: Any = None
) -> Machine | None:
    ambient_cc: tuple[int, int] | None = None
    for src in (context, raw_traits):
        if isinstance(src, Mapping):
            ambient_cc = _parse_cc(src.get("compute_capability", src.get("sm")))
            if ambient_cc is not None:
                break
    raw = hardware if hardware is not None else host_kind
    if isinstance(raw, Machine):
        if raw.kind == "cuda" and not raw.card_compute_cap and ambient_cc is not None:
            ids = raw.gpu_ids or ("GPU-0",)
            return dataclasses.replace(raw, gpu_ids=ids, card_compute_cap=(ambient_cc,) * len(ids))
        return raw
    if raw is None:
        if ambient_cc is None:
            return None
        return Machine(kind="cuda", gpu_ids=("GPU-0",), card_compute_cap=(ambient_cc,))
    if isinstance(raw, Mapping):
        kind_raw = str(raw.get("kind") or raw.get("device") or "cpu").strip().lower()
        kind_raw = kind_raw.replace("-", "_")
        cc = _parse_cc(raw.get("compute_capability", raw.get("sm")))
        cc = cc or _HOST_CC.get(kind_raw) or ambient_cc
        if kind_raw in ("gpu", "cuda", *_HOST_CC):
            kind = "cuda"
        elif kind_raw in _APPLE_HOST_KINDS:
            kind = "mps"
        else:
            kind = kind_raw or "cpu"
        count = int(
            raw.get("gpu_count") or raw.get("gpus") or raw.get("num_gpus") or (kind == "cuda")
        )
        ids = tuple(f"GPU-{i}" for i in range(count)) if kind == "cuda" else ()
        caps = (cc,) * count if kind == "cuda" and cc is not None else ()
        return Machine(kind=kind, gpu_ids=ids, card_compute_cap=caps)
    kind_raw = str(getattr(raw, "kind", raw)).strip().lower().replace("-", "_")
    cc = _HOST_CC.get(kind_raw) or ambient_cc
    if kind_raw in ("gpu", "cuda", *_HOST_CC):
        ids = ("GPU-0",) if cc is not None else ()
        caps = (cc,) if cc is not None else ()
        return Machine("cuda", gpu_ids=ids, card_compute_cap=caps)
    if kind_raw in _APPLE_HOST_KINDS:
        return Machine("mps")
    return Machine(kind_raw or "cpu")


def _quant_list(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return tuple(p.strip() for p in raw.split(",") if p.strip())
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        return tuple(str(p).strip() for p in raw if str(p).strip())
    return ()


def _expand_export_target(
    block_options: dict[str, Any], *, is_quantized_input: bool
) -> tuple[Any, bool]:
    fmt = str(block_options["format"] or "gguf").strip().lower()
    surgery = bool(block_options.pop("surgery", False))
    rotate = bool(block_options.pop("rotate", False))
    slice_mlp = bool(block_options.pop("slice_mlp", False))
    drop_subblocks = bool(block_options.pop("drop_subblocks", False))
    if fmt in ("gguf", "vllm", "mlx", "torchao"):
        export_kind = f"quantize_{fmt}"
    elif fmt == "ollama":
        block_options["format"] = "gguf"
        block_options.setdefault("ollama", True)
        export_kind = "quantize_gguf"
    else:
        export_kind = "export"
    prune_quant = is_quantized_input and block_options.get("prune_experts") is not None
    chain: list[str] = []
    if surgery:
        chain.append("abliterate")
    if rotate:
        chain.append("rotate")
    if prune_quant:
        chain.append("prune_experts")
    if slice_mlp:
        chain.append("slice_mlp")
    if drop_subblocks:
        chain.append("drop_subblocks")
    chain.append(export_kind)
    pre_ptq = bool(surgery or rotate or slice_mlp or prune_quant)
    return (chain if len(chain) > 1 else export_kind), pre_ptq


def _target_block_kinds(target: Any, fmt: Any) -> tuple[str, ...]:
    if not isinstance(target, (str, Sequence)) or isinstance(target, (bytes, bytearray)):
        return ()
    names = [target] if isinstance(target, str) else list(target)
    kinds: list[str] = []
    for name in names:
        if not isinstance(name, str):
            return ()
        blk = find_block(name)
        if blk is None:
            continue
        if blk.kind == "quantize":
            blk = find_block(f"export_{fmt or 'gguf'}") or blk
        kinds.append(blk.kind)
    return tuple(kinds)


def _quant_option_variants(
    target_kinds: tuple[str, ...], block_options: dict[str, Any], quants: tuple[str, ...]
) -> list[dict[str, Any]]:
    if not quants:
        return [block_options]
    if "quantize_gguf" in target_kinds or "dynamic_gguf" in target_kinds:
        if "quant" not in block_options:
            block_options["quant"] = ",".join(quants)
        return [block_options]
    if "quantize_vllm" in target_kinds or "quantize_torchao" in target_kinds:
        if "scheme" not in block_options:
            return [{**block_options, "scheme": q} for q in quants]
        return [block_options]
    if "quantize_mlx" in target_kinds:
        variants: list[dict[str, Any]] = []
        for q in quants:
            low = q.lower()
            hit = _MLX_BITS_RE.fullmatch(low)
            if low in MLX_FIXED_MODES and "q_mode" not in block_options:
                variants.append({**block_options, "q_mode": low})
            elif hit and "q_bits" not in block_options:
                variants.append({**block_options, "q_bits": int(hit.group(1))})
            else:
                variants.append(block_options)
        return variants or [block_options]
    return [block_options]


def check_compatibility(
    target: Any = None,
    *,
    model: str | Path | compat.ModelTraits | None = None,
    hardware: Any = None,
    allow_hub: bool = False,
    **options: Any,
) -> Any:
    """Check block, recipe, or export compatibility before downloading weights."""
    extra = dict(options)
    host_kind = extra.pop("host_kind", None)
    raw_traits = extra.pop("model_traits", None)
    if raw_traits is None:
        raw_traits = extra.pop("traits", None)
    strict_unshipped = extra.pop("strict_unshipped", True)
    known: dict[str, Any] = {"draft": True}
    for src, dst, coerce in (
        ("has_reflection_lm", "can_reflect", bool),
        ("check_task_sets", "looks_up", bool),
        ("export_mode", "export_mode", None),
    ):
        val = extra.pop(src, None)
        if val is not None:
            known[dst] = coerce(val) if coerce else val
    nested = extra.pop("options", None)
    block_options = {**nested, **extra} if isinstance(nested, Mapping) else extra
    raw_ctx = block_options.get("context")
    ctx_map: dict[str, Any] = (
        dict(block_options.pop("context")) if isinstance(raw_ctx, Mapping) else {}
    )
    is_quantized_input = bool(
        block_options.pop("is_quantized_input", False) or ctx_map.get("is_quantized_input")
    )
    qt = block_options.pop("quant_types", None)
    eq = block_options.pop("export_quant", None)
    raw_quants = next(
        (
            v
            for v in (qt, ctx_map.get("quant_types"), eq, ctx_map.get("export_quant"))
            if v is not None
        ),
        None,
    )
    quants = _quant_list(raw_quants)
    export_call = target is None
    pre_ptq = False
    if export_call:
        if "format" not in block_options:
            raise TypeError("check_compatibility needs a block, a recipe, or format=.")
        target, pre_ptq = _expand_export_target(
            block_options, is_quantized_input=is_quantized_input
        )
    if isinstance(target, (str, Path)) and find_block(target) is None:
        target = read_recipe(find_recipe(target))
    target_kinds = _target_block_kinds(target, block_options.get("format"))
    if target_kinds and ctx_map:
        target_reads = set().union(*(accepted(k) for k in target_kinds))
        for key in ("prune_experts", "imatrix", "allow_custom_runtime"):
            if (
                key in ctx_map
                and ctx_map[key] not in (None, False)
                and key not in block_options
                and key in target_reads
            ):
                block_options[key] = ctx_map[key]
    if isinstance(raw_traits, Mapping) and raw_traits.get("trainable_lm_head") is True:
        ctx_map.setdefault("trainable_lm_head", True)
    if ctx_map:
        known["context"] = ctx_map
    chosen = raw_traits if raw_traits is not None else model
    if chosen is None or isinstance(chosen, compat.ModelTraits):
        traits = chosen
    elif isinstance(chosen, Mapping):
        merged = (
            {"source": str(model), **chosen}
            if model is not None
            and not isinstance(model, compat.ModelTraits)
            and "source" not in chosen
            else chosen
        )
        traits = compat.traits_from_mapping(merged)
    else:
        traits = compat.inspect_model_traits(str(chosen), allow_hub=allow_hub)
    if is_quantized_input and (pre_ptq or not export_call):
        if traits is None:
            traits = compat.traits_from_mapping({"is_quantized": True})
        elif not traits.is_quantized:
            traits = dataclasses.replace(
                traits, quantization_config={"quant_method": "pre-quantized"}
            )
    machine = _compat_machine(hardware, host_kind, raw_traits, ctx_map)
    variants = _quant_option_variants(target_kinds, block_options, quants)
    reports = [
        compat.check(target, model=traits, options=opts, machine=machine, **known)
        for opts in variants
    ]
    report = reports[0]
    if len(reports) > 1:
        merged_f = [f for r in reports for f in r.findings]
        once = {(f.code, f.message): f for f in reversed(merged_f)}
        ordered = sorted(reversed(once.values()), key=lambda f: not f.is_blocking)
        report = dataclasses.replace(report, findings=tuple(ordered))
    if not strict_unshipped:
        return dataclasses.replace(
            report, findings=tuple(f for f in report.findings if f.code != "stage_not_available")
        )
    return report
