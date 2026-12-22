"""Lazy Python SDK implementation helpers delegated from :mod:`actuator`."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from actuator.cli.commands._sdk_helpers_ops import (
    _CHAIN_KWARGS as _CHAIN_KWARGS,
    _EVAL_DEFAULTS as _EVAL_DEFAULTS,
    _EXPORT_DEFAULTS as _EXPORT_DEFAULTS,
    _HARNESS_COMPAT_KWARGS as _HARNESS_COMPAT_KWARGS,
    _compat_for_str_or_path as _compat_for_str_or_path,
    _evaluate_harness_sdk as _evaluate_harness_sdk,
    _resolve_compat_block_name as _resolve_compat_block_name,
    _traits_from_model_arg as _traits_from_model_arg,
    _validate_sequence_kwargs as _validate_sequence_kwargs,
    chat_with_run as chat_with_run,
    check_compatibility_sdk as check_compatibility_sdk,
    evaluate_sdk as evaluate_sdk,
    export_sdk as export_sdk,
    extract_options as extract_options,
    find_artifact,
    list_output_files as list_output_files,
    read_receipt_safe,
)
from actuator.cli.commands._sdk_helpers_transforms import (
    _ABLITERATE_DEFAULTS as _ABLITERATE_DEFAULTS,
    _COMPRESS_GGUF_DEFAULTS as _COMPRESS_GGUF_DEFAULTS,
    _CONVERT_DEFAULTS as _CONVERT_DEFAULTS,
    abliterate_sdk as abliterate_sdk,
    compress_gguf_sdk as compress_gguf_sdk,
    convert_sdk as convert_sdk,
    merge_sdk as merge_sdk,
)

_RUN_CLI_BOOL_FLAGS: dict[str, str] = {
    "allow_high_lr": "--allow-high-lr",
    "early_stop": "--early-stop",
    "agem": "--agem",
    "export_anyway": "--export-anyway",
    "no_cache": "--no-cache",
}
_RUN_CLI_VALUE_FLAGS: dict[str, str] = {
    "preserve_kl": "--preserve-kl",
    "replay_mix": "--replay-mix",
    "adaptive_kl": "--adaptive-kl",
    "adaptive_kl_ema": "--adaptive-kl-ema",
    "adaptive_kl_factor": "--adaptive-kl-factor",
    "safety_data": "--safety-data",
    "new_run_id": "--new-run-id",
    "gguf_file": "--gguf-file",
}
_INPROCESS_SUPPORTED_CLI_KEYS: frozenset[str] = frozenset(
    {
        "allow_high_lr",
        "early_stop",
        "preserve_kl",
        "replay_mix",
        "adaptive_kl",
        "adaptive_kl_ema",
        "adaptive_kl_factor",
        "safety_data",
        "agem",
        "no_cache",
        "new_run_id",
        "gguf_file",
    }
)

_TRAIN_DEFAULTS: dict[str, Any] = {
    "model": None,
    "gguf_file": None,
    "gguf_packed": None,
    "offload_layers": None,
    "engram_offload": None,
    "vram_limit_gb": None,
    "vllm_weight_sharing": None,
    "actgra_rank": None,
    "actgra_remainder_bits": None,
    "goal": None,
    "method": None,
    "engine": None,
    "preset": "balanced",
    "eval_mode": "fast",
    "strict_gate": False,
    "export_mode": None,
    "canary": False,
    "safety_canary": False,
    "preserve_safety": False,
    "safety_data": None,
    "judge": None,
    "control": None,
    "preserve_kl": None,
    "replay_mix": None,
    "adaptive_kl": None,
    "adaptive_kl_ema": None,
    "adaptive_kl_factor": None,
    "agem": False,
    "early_stop": False,
    "harness": None,
    "coopt": "off",
    "harness_opt": None,
    "reflection_model": None,
    "reflection_api_base": None,
    "guard": False,
    "efficiency_shaping": False,
    "out": None,
    "overwrite": False,
    "dry_run": False,
    "gpus": 1,
    "fsdp_offload": False,
    "full_finetuning": False,
    "reward": None,
    "teacher": None,
    "columns": None,
    "mix_weights": None,
    "dev": None,
    "unseen": None,
    "verbose": False,
}
_TRAIN_VALUE_FLAGS: tuple[tuple[str, str], ...] = (
    ("model", "--model"),
    ("gguf_file", "--gguf-file"),
    ("vram_limit_gb", "--vram-limit-gb"),
    ("actgra_rank", "--actgra-rank"),
    ("actgra_remainder_bits", "--actgra-remainder-bits"),
    ("goal", "--goal"),
    ("method", "--method"),
    ("preset", "--recipe"),
    ("engine", "--engine"),
    ("export_mode", "--export"),
    ("safety_data", "--safety-data"),
    ("out", "--out"),
    ("reward", "--reward"),
    ("teacher", "--teacher"),
    ("dev", "--dev"),
    ("unseen", "--unseen"),
    ("preserve_kl", "--preserve-kl"),
    ("replay_mix", "--replay-mix"),
    ("adaptive_kl", "--adaptive-kl"),
    ("adaptive_kl_ema", "--adaptive-kl-ema"),
    ("adaptive_kl_factor", "--adaptive-kl-factor"),
    ("harness", "--harness"),
    ("harness_opt", "--harness-opt"),
    ("reflection_model", "--reflection-model"),
    ("reflection_api_base", "--reflection-api-base"),
)
_TRAIN_BOOL_FLAGS: tuple[tuple[str, str], ...] = (
    ("strict_gate", "--strict-gate"),
    ("safety_canary", "--safety-canary"),
    ("preserve_safety", "--preserve-safety"),
    ("overwrite", "--overwrite"),
    ("dry_run", "--dry-run"),
    ("fsdp_offload", "--fsdp-offload"),
    ("full_finetuning", "--full-finetuning"),
    ("agem", "--agem"),
    ("early_stop", "--early-stop"),
    ("guard", "--guard"),
    ("efficiency_shaping", "--efficiency-shaping"),
    ("verbose", "--verbose"),
)

_RUN_KNOWN_KEYS = frozenset(
    {
        "out",
        "overwrite",
        "dry_run",
        "eval_mode",
        "strict_gate",
        "export_mode",
        "canary",
        "safety_canary",
        "preserve_safety",
        "judge",
        "reflection_model",
        "reflection_api_base",
        "gpus",
        "fsdp_offload",
        "verbose",
    }
)


def _normalize_control(
    control: Any,
    *,
    preserve_kl: float | None = None,
    replay_mix: str | float | None = None,
    adaptive_kl: float | None = None,
    agem: bool = False,
) -> dict[str, Any] | None:
    cfg: dict[str, Any] = {}
    if control is not None:
        if hasattr(control, "to_dict"):
            cfg = dict(control.to_dict())
        elif isinstance(control, Mapping):
            cfg = dict(control)
        else:
            raise TypeError(
                f"control must be a ControlConfig, dict, or None; got {type(control).__name__}"
            )
    if any(x is not None for x in (preserve_kl, replay_mix, adaptive_kl)) or agem:
        from actuator.cli._main import parse_control_flags

        cli_ctrl = parse_control_flags(
            argparse.Namespace(
                preserve_kl=preserve_kl,
                replay_mix=str(replay_mix) if replay_mix is not None else None,
                adaptive_kl=adaptive_kl,
                agem=agem,
            )
        )
        if cli_ctrl:
            for key, val in cli_ctrl.items():
                if key == "preserve" and isinstance(cfg.get("preserve"), Mapping):
                    cfg["preserve"] = {**cfg["preserve"], **val}
                else:
                    cfg[key] = val
    return cfg or None


def _split_eval_mode_and_judge(eval_mode: str | None, judge: str | None) -> tuple[str, str | None]:
    if eval_mode is None:
        return "fast", judge
    text = str(eval_mode).strip()
    if text.startswith("judge:group:"):
        from actuator.errors import ActuatorRefusal

        raise ActuatorRefusal(
            "eval_mode='judge:group:<model>' is a relative group GRPO reward spec, not a "
            "pairwise Verdict judge. Pass reward='judge:group:<model>' for GRPO training or "
            "eval_mode='judge:<model>' for blind pairwise evaluation."
        )
    if text.startswith("judge:"):
        parsed_judge = text.removeprefix("judge:").strip()
        if not parsed_judge:
            from actuator.errors import ActuatorRefusal

            raise ActuatorRefusal("eval_mode='judge:<model>' requires a non-empty model name.")
        return "fast", judge or parsed_judge
    return text, judge


def _result_from_pipeline(result: Any, *, out_dir: Path, recipe_text: str | None = None) -> Any:
    from actuator import RunResult, Verdict

    if isinstance(result, RunResult):
        return result
    receipt = getattr(result, "receipt", None)
    if receipt is None:
        receipt = read_receipt_safe(out_dir)
    artifact = (
        getattr(result, "artifact", None)
        or getattr(result, "artifact_path", None)
        or getattr(result, "export_path", None)
        or (result.get("final_artifact") if isinstance(result, Mapping) else None)
    )
    artifact_path = Path(artifact) if artifact is not None else find_artifact(out_dir, receipt)
    if receipt is None and isinstance(result, Mapping):
        receipt = dict(result)
    verdict = Verdict.from_receipt(receipt)
    exit_code = getattr(result, "exit_code", None)
    if not isinstance(exit_code, int):
        exit_code = 2 if verdict.blocks_export else 0
    return RunResult(
        out_dir=out_dir,
        exit_code=exit_code,
        verdict=verdict,
        artifact=artifact_path,
        recipe=recipe_text,
        receipt=receipt,
    )


def _build_train_argv(
    sources: list[str], opts: Mapping[str, Any], overrides: Mapping[str, Any]
) -> list[str]:
    from actuator.eval.spec import normalize_canary_suites

    resolved_eval, resolved_judge = _split_eval_mode_and_judge(opts["eval_mode"], opts["judge"])
    argv: list[str] = ["train", *sources]
    for key, flag in _TRAIN_VALUE_FLAGS:
        val = opts[key]
        if val is not None and (key not in ("preset", "engine") or bool(val)):
            argv += [flag, str(val)]
    if opts["gguf_packed"] is not None:
        gp = opts["gguf_packed"]
        argv += ["--gguf-packed", "true" if gp is True else ("false" if gp is False else str(gp))]
    for key, flag in (
        ("offload_layers", "--offload-layers"),
        ("engram_offload", "--engram-offload"),
        ("vllm_weight_sharing", "--vllm-weight-sharing"),
    ):
        if opts[key] is not None:
            argv += [flag, "none" if opts[key] is False else str(opts[key])]
    argv += ["--eval", f"judge:{resolved_judge}" if resolved_judge else resolved_eval]
    canary_suites = normalize_canary_suites(opts["canary"])
    if canary_suites:
        argv.append(
            "--canary" if canary_suites == ("general",) else f"--canary={','.join(canary_suites)}"
        )
    if opts["gpus"] != 1:
        argv += ["--gpus", str(opts["gpus"])]
    if opts["columns"] is not None:
        cols = opts["columns"]
        argv += [
            "--columns",
            ",".join(f"{k}={v}" for k, v in cols.items())
            if isinstance(cols, Mapping)
            else str(cols),
        ]
    if opts["mix_weights"] is not None:
        mw = opts["mix_weights"]
        argv += ["--mix-weights", mw if isinstance(mw, str) else ",".join(str(w) for w in mw)]
    if opts["coopt"] and str(opts["coopt"]).strip().lower() != "off":
        argv += ["--coopt", str(opts["coopt"])]
    for key, flag in _TRAIN_BOOL_FLAGS:
        if opts[key]:
            argv.append(flag)
    for key, val in overrides.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(val, bool):
            argv.append(flag if val else "--no-" + key.replace("_", "-"))
        elif isinstance(val, (dict, list)):
            argv += [flag, json.dumps(val)]
        elif val is not None:
            argv += [flag, str(val)]
    return argv


def train_sdk(data: str | Path | Sequence[str | Path] | None, kwargs: Mapping[str, Any]) -> Any:
    from actuator import RunResult, Verdict
    from actuator.cli import _main as cli_main

    opts = dict(_TRAIN_DEFAULTS)
    overrides: dict[str, Any] = {}
    for k, v in kwargs.items():
        if k in opts:
            opts[k] = v
        else:
            overrides[k] = v
    sources = (
        []
        if data is None
        else ([str(data)] if isinstance(data, (str, Path)) else [str(d) for d in data])
    )
    resolved_control = _normalize_control(
        opts["control"],
        preserve_kl=opts["preserve_kl"],
        replay_mix=opts["replay_mix"],
        adaptive_kl=opts["adaptive_kl"],
        agem=opts["agem"],
    )
    argv = _build_train_argv(sources, opts, overrides)
    parsed = cli_main.build_parser().parse_args(argv)
    if resolved_control is not None:
        parsed.control = resolved_control
    if opts["dry_run"]:
        preview: dict[str, Any] = dict.fromkeys(
            ("recipe", "settings", "split", "command", "out", "estimate", "refused")
        )
        with contextlib.redirect_stdout(io.StringIO()):
            code = cli_main._train(parsed, preview)
        return RunResult(
            out_dir=Path(preview.get("out") or opts["out"] or "runs/dry-run"),
            exit_code=code,
            verdict=Verdict(status="dry_run", summary="Read-only dry run; nothing was trained."),
            artifact=None,
            recipe=preview.get("recipe"),
            receipt=None,
        )
    code = cli_main._train(parsed)
    out_path = Path(getattr(parsed, "claimed", None) or parsed.out or opts["out"] or "runs")
    receipt = read_receipt_safe(out_path)
    recipe_file = out_path / "recipe.yaml"
    return RunResult(
        out_dir=out_path,
        exit_code=code,
        verdict=Verdict.from_receipt(receipt),
        artifact=find_artifact(out_path, receipt),
        recipe=recipe_file.read_text(encoding="utf-8") if recipe_file.is_file() else None,
        receipt=receipt,
    )


def _deep_copy_mapping(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _deep_copy_mapping(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_copy_mapping(v) for v in obj]
    return obj


def _apply_recipe_overrides(
    document: Mapping[str, Any], overrides: Mapping[str, Any]
) -> dict[str, Any]:
    merged: dict[str, Any] = _deep_copy_mapping(document)
    for raw_key, val in overrides.items():
        parts = [p for p in str(raw_key).split(".") if p]
        if not parts:
            continue
        cursor: dict[str, Any] = merged
        for part in parts[:-1]:
            if not isinstance(cursor.get(part), dict):
                cursor[part] = {}
            cursor = cursor[part]
        leaf = parts[-1]
        if isinstance(val, Mapping) and isinstance(cursor.get(leaf), dict):
            cursor[leaf] = _apply_recipe_overrides(cursor[leaf], val)
        else:
            cursor[leaf] = _deep_copy_mapping(val)
    if isinstance(merged.get("budget"), dict):
        override_keys = {str(k) for k in overrides}
        nested = (
            set(overrides["budget"].keys())
            if isinstance(overrides.get("budget"), Mapping)
            else set()
        )
        set_steps = "budget.steps" in override_keys or "steps" in nested
        set_epochs = "budget.epochs" in override_keys or "epochs" in nested
        if set_steps and not set_epochs:
            merged["budget"].pop("epochs", None)
        elif set_epochs and not set_steps:
            merged["budget"].pop("steps", None)
    return merged


def _dump_recipe_doc(obj: Any) -> dict[str, Any]:
    base_doc = obj.model_dump(
        mode="python", exclude={"source"}, exclude_none=True, exclude_unset=True
    )
    if (
        isinstance(base_doc.get("budget"), dict)
        and "epochs" in base_doc["budget"]
        and "steps" in base_doc["budget"]
    ):
        base_doc["budget"].pop("steps", None)
    return base_doc


def _try_run_object_inprocess(
    recipe: Any,
    opts: Mapping[str, Any],
    cli_overrides: Mapping[str, Any],
    doc_overrides: Mapping[str, Any],
    resolved_eval: str | None,
    resolved_judge: str | None,
) -> Any | None:
    from actuator.cli import _main as cli_main
    from actuator.cli import launch
    from actuator.errors import ActuatorRefusal
    from actuator.recipes.stages import PipelineRecipe, parse_pipeline_recipe

    if isinstance(recipe, PipelineRecipe):
        from actuator.recipes.pipeline import run_pipeline_recipe

        bad = [k for k in cli_overrides if k not in ("new_run_id", "export_anyway")]
        if bad:
            raise ActuatorRefusal(
                f"actuator.run() cannot apply {', '.join(bad)} directly to a multi-step PipelineRecipe (steps:). "
                "Set step-level options inside the pipeline document or pass overrides via recipe fields."
            )
        active = (
            parse_pipeline_recipe(
                _apply_recipe_overrides(_dump_recipe_doc(recipe), doc_overrides),
                source=recipe.source,
            )
            if doc_overrides
            else recipe
        )
        if opts["reflection_model"] is not None or opts["reflection_api_base"] is not None:
            active = cli_main._apply_pipeline_reflection_overrides(
                active, opts["reflection_model"], opts["reflection_api_base"]
            )
        target_out = Path(opts["out"]) if opts["out"] is not None else Path(active.report)
        res = run_pipeline_recipe(
            active,
            out_dir=target_out,
            overwrite=opts["overwrite"],
            dry_run=opts["dry_run"],
            verbose=opts["verbose"],
            new_run_id=cli_overrides.get("new_run_id"),
            reflection_model=opts["reflection_model"],
            reflection_api_base=opts["reflection_api_base"],
            strict_gate=bool(opts["strict_gate"]) if opts["strict_gate"] is not None else False,
            gpus=opts["gpus"],
            export_mode=opts["export_mode"],
        )
        return _result_from_pipeline(res, out_dir=target_out)

    runner = launch._pipeline_runner()
    if not (
        runner is not None
        and opts["gpus"] == 1
        and resolved_eval != "strict"
        and set(cli_overrides) <= _INPROCESS_SUPPORTED_CLI_KEYS
        and opts["reflection_model"] is None
        and opts["reflection_api_base"] is None
    ):
        return None
    active = recipe
    eff_doc = dict(doc_overrides)
    if "gguf_file" in cli_overrides:
        eff_doc["gguf_file"] = str(cli_overrides["gguf_file"])
    if eff_doc:
        from actuator.recipes.schema import parse_recipe

        active = parse_recipe(
            _apply_recipe_overrides(_dump_recipe_doc(active), eff_doc),
            source=getattr(active, "source", "<recipe>"),
        )
    if cli_overrides.get("allow_high_lr"):
        from actuator.recipes.schema import PreFlightSection

        pf = getattr(active, "pre_flight", None)
        active = active.model_copy(
            update={
                "pre_flight": pf.model_copy(update={"allow_high_lr": True})
                if pf is not None
                else PreFlightSection(allow_high_lr=True)
            }
        )
    if cli_overrides.get("early_stop"):
        from actuator.recipes.pipeline import early_stopped

        active = early_stopped(active)
    ctrl_args = SimpleNamespace(
        preserve_kl=cli_overrides.get("preserve_kl"),
        replay_mix=cli_overrides.get("replay_mix"),
        adaptive_kl=cli_overrides.get("adaptive_kl"),
        adaptive_kl_ema=cli_overrides.get("adaptive_kl_ema"),
        adaptive_kl_factor=cli_overrides.get("adaptive_kl_factor"),
        preserve_safety=bool(opts["preserve_safety"]),
        safety_data=cli_overrides.get("safety_data"),
        agem=bool(cli_overrides.get("agem", False)),
    )
    ctrl_merged = cli_main.parse_control_flags(ctrl_args, base=getattr(active, "control", None))
    if (ctrl_merged) is not None:
        active = active.model_copy(update={"control": ctrl_merged})
    if resolved_eval == "none" and (opts["safety_canary"] or opts["preserve_safety"]):
        from actuator.eval.spec import eval_unscored

        flag = "--safety-canary" if opts["safety_canary"] else "--preserve-safety"
        refusal = eval_unscored(
            "safety calibration check",
            flag,
            "none",
            "eval_mode='none'",
            leave_mode="Use eval_mode='fast' or 'strict'",
            leave_check=f"omit {flag}",
        )
        if (refusal) is not None:
            raise ActuatorRefusal(f"{refusal} Nothing was written.", code="canary_unscored")
    target_out = (
        Path(opts["out"])
        if opts["out"] is not None
        else Path(getattr(active, "report", "runs/run"))
    )
    res = runner(
        active,
        out_dir=target_out,
        overwrite=opts["overwrite"],
        dry_run=opts["dry_run"],
        eval_mode=resolved_eval,
        strict_gate=opts["strict_gate"],
        export_mode=opts["export_mode"],
        canary=opts["canary"],
        safety_audit=(True if (opts["safety_canary"] or opts["preserve_safety"]) else None),
        judge=resolved_judge,
        use_cache=not bool(cli_overrides.get("no_cache", False)),
        new_run_id=cli_overrides.get("new_run_id"),
    )
    return _result_from_pipeline(res, out_dir=target_out)


def _materialize_recipe(
    recipe: Any, doc_overrides: Mapping[str, Any]
) -> tuple[Path, tempfile.TemporaryDirectory[str] | None]:
    from actuator.cli import _main as cli_main

    if isinstance(recipe, Mapping) or hasattr(recipe, "model_dump"):
        td = tempfile.TemporaryDirectory(prefix="actuator-sdk-recipe-")
        base = dict(recipe) if isinstance(recipe, Mapping) else _dump_recipe_doc(recipe)
        payload = _apply_recipe_overrides(base, doc_overrides) if doc_overrides else base
        p = Path(td.name) / "recipe.yaml"
        p.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
        return p, td
    candidate = Path(str(recipe))
    if candidate.is_file():
        if not doc_overrides:
            return candidate, None
        import yaml
        from actuator.recipes.schema import _read_recipe_document

        base_doc, _, _ = _read_recipe_document(candidate)
        td = tempfile.TemporaryDirectory(prefix="actuator-sdk-override-")
        p = Path(td.name) / "recipe.yaml"
        p.write_text(
            yaml.safe_dump(_apply_recipe_overrides(base_doc, doc_overrides), sort_keys=False),
            encoding="utf-8",
        )
        return p, td
    _, catalog_yaml = cli_main._fetch_catalog_text(str(recipe))
    td = tempfile.TemporaryDirectory(prefix="actuator-sdk-catalog-")
    p = Path(td.name) / "recipe.yaml"
    if doc_overrides:
        import yaml

        loaded = yaml.safe_load(catalog_yaml)
        p.write_text(
            yaml.safe_dump(_apply_recipe_overrides(loaded, doc_overrides), sort_keys=False)
            if isinstance(loaded, Mapping)
            else catalog_yaml,
            encoding="utf-8",
        )
    else:
        p.write_text(catalog_yaml, encoding="utf-8")
    return p, td


def run_sdk(recipe: Any, kwargs: Mapping[str, Any]) -> Any:
    from actuator import RunResult, Verdict
    from actuator.cli import _main as cli_main

    opts: dict[str, Any] = {
        "out": None,
        "overwrite": False,
        "dry_run": False,
        "eval_mode": None,
        "strict_gate": None,
        "export_mode": None,
        "canary": None,
        "safety_canary": False,
        "preserve_safety": False,
        "judge": None,
        "reflection_model": None,
        "reflection_api_base": None,
        "gpus": 1,
        "fsdp_offload": False,
        "verbose": False,
    }
    cli_overrides: dict[str, Any] = {}
    doc_overrides: dict[str, Any] = {}
    for k, v in kwargs.items():
        if k in opts:
            opts[k] = v
        elif k in _RUN_CLI_BOOL_FLAGS or k in _RUN_CLI_VALUE_FLAGS:
            if v is not None:
                cli_overrides[k] = v
        else:
            doc_overrides[k] = v
    resolved_eval, resolved_judge = (
        _split_eval_mode_and_judge(opts["eval_mode"], opts["judge"])
        if opts["eval_mode"] is not None
        else (None, opts["judge"])
    )
    if not isinstance(recipe, (str, Path, Mapping)):
        fast = _try_run_object_inprocess(
            recipe, opts, cli_overrides, doc_overrides, resolved_eval, resolved_judge
        )
        if (fast) is not None:
            return fast

    recipe_path, temp_dir = _materialize_recipe(recipe, doc_overrides)
    try:
        argv: list[str] = ["run", str(recipe_path)]
        for k, flag in (
            ("out", "--out"),
            ("export_mode", "--export"),
            ("reflection_model", "--reflection-model"),
            ("reflection_api_base", "--reflection-api-base"),
        ):
            if opts[k] is not None:
                argv += [flag, str(opts[k])]
        if resolved_judge:
            argv += ["--eval", f"judge:{resolved_judge}"]
        elif resolved_eval is not None:
            argv += ["--eval", resolved_eval]
        if opts["canary"]:
            from actuator.eval.spec import normalize_canary_suites

            suites = normalize_canary_suites(opts["canary"])
            if suites:
                argv.append(
                    "--canary" if suites == ("general",) else f"--canary={','.join(suites)}"
                )
        for k, flag in (
            ("overwrite", "--overwrite"),
            ("dry_run", "--dry-run"),
            ("strict_gate", "--strict-gate"),
            ("safety_canary", "--safety-canary"),
            ("preserve_safety", "--preserve-safety"),
            ("fsdp_offload", "--fsdp-offload"),
            ("verbose", "--verbose"),
        ):
            if opts[k]:
                argv.append(flag)
        if opts["gpus"] != 1:
            argv += ["--gpus", str(opts["gpus"])]
        for ck, cv in cli_overrides.items():
            if ck in _RUN_CLI_BOOL_FLAGS and cv:
                argv.append(_RUN_CLI_BOOL_FLAGS[ck])
            elif ck in _RUN_CLI_VALUE_FLAGS:
                argv += [_RUN_CLI_VALUE_FLAGS[ck], str(cv)]
        parsed = cli_main.build_parser().parse_args(argv)
        if opts["dry_run"]:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli_main._cmd_run(parsed)
            return RunResult(
                out_dir=Path(opts["out"]) if opts["out"] is not None else Path("runs/dry-run"),
                exit_code=code,
                verdict=Verdict(
                    status="dry_run", summary="Read-only dry run; nothing was trained."
                ),
                recipe=buf.getvalue(),
            )
        code = cli_main._cmd_run(parsed)
        out_path = Path(getattr(parsed, "claimed", None) or opts["out"] or "runs")
        receipt = read_receipt_safe(out_path)
        return RunResult(
            out_dir=out_path,
            exit_code=code,
            verdict=Verdict.from_receipt(receipt),
            artifact=find_artifact(out_path, receipt),
            recipe=recipe_path.read_text(encoding="utf-8") if recipe_path.is_file() else None,
            receipt=receipt,
        )
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()
