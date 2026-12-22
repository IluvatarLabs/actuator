"""SDK utilities, chat, evaluation, export, and compatibility checking helpers."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_CHAIN_KWARGS = frozenset({"model_traits", "host_kind", "allow_custom_runtime", "context"})
_HARNESS_COMPAT_KWARGS = frozenset(
    {"hardware", "strict_unshipped", "has_reflection_lm", "check_task_sets"}
)
_EVAL_DEFAULTS: dict[str, Any] = {
    "redteam": False,
    "redteam_pack": None,
    "attacker": None,
    "judge": None,
    "device": None,
    "dtype": None,
    "batch_size": None,
    "effort_frontier": "off",
    "k_attempts": 3,
    "base_rollouts": None,
    "candidate_rollouts": None,
    "effort_frontier_arms": None,
    "rollout_runner": None,
    "llm_url": None,
    "harness_patch": None,
    "reasoning_effort": None,
}
_EXPORT_DEFAULTS: dict[str, Any] = {
    "gguf": None,
    "quant": None,
    "imatrix": False,
    "ollama": None,
    "ollama_replace": False,
    "merged": False,
    "torchao": None,
    "vllm": None,
    "mlx": False,
    "q_bits": None,
    "adapter": False,
    "bundle": False,
    "harness_patch": False,
    "acl_scope": None,
    "no_judge": False,
    "export_anyway": False,
    "converter": None,
    "target_vram": None,
    "max_kld": None,
    "alloc_mode": "imatrix",
    "allocation": None,
    "context": None,
    "kv_quant": None,
    "cpu_moe": None,
    "calibration_mode": "full",
    "calibration_data": None,
    "calibration_mix": 0.3,
    "eval_data": None,
    "prune_experts": None,
    "trim_vocab": None,
    "allow_unverified": False,
    "allow_custom_runtime": False,
    "no_nextn": False,
    "mtp": False,
    "pre_transform": "none",
    "algorithm": "rtn",
    "block_size": None,
    "mlx_method": "convert",
    "q_mode": "affine",
    "q_group_size": None,
    "quant_predicate": None,
    "target_bpw": None,
    "dwq_cache_targets": None,
    "verbose": False,
}


def extract_options(
    func_name: str, defaults: Mapping[str, Any], options: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate ``options`` against ``defaults`` (raising ``TypeError`` on unknown keys)."""
    unknown = [k for k in options if k not in defaults]
    if unknown:
        raise TypeError(f"{func_name}() got an unexpected keyword argument {unknown[0]!r}")
    return {**defaults, **options}


def read_receipt_safe(out_dir: Path) -> dict[str, Any] | None:
    receipt_path = out_dir / "receipt.json"
    if not receipt_path.is_file():
        return None
    try:
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def find_artifact(out_dir: Path, receipt: Mapping[str, Any] | None = None) -> Path | None:
    resolved = receipt if receipt is not None else read_receipt_safe(out_dir)
    if isinstance(resolved, Mapping):
        export_block = resolved.get("export")
        if isinstance(export_block, Mapping) and export_block.get("path"):
            exported = Path(str(export_block["path"]))
            if exported.exists():
                return exported
    for name in (
        "decision_bundle",
        "router_bundle",
        "bundle",
        "harness_patch",
        "export-adapter",
        "export-native",
        "adapter",
        "model",
        "export-native.scoring",
    ):
        candidate = out_dir / name
        if candidate.is_dir():
            return candidate
    return None


def list_output_files(out_path: Path) -> tuple[str, ...]:
    if not out_path.is_dir():
        return ()
    return tuple(sorted(str(p.relative_to(out_path)) for p in out_path.rglob("*") if p.is_file()))


def chat_with_run(
    run_res: Any,
    prompt: str | Sequence[Mapping[str, Any]],
    *,
    compare: str | bool | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    thinking: bool | None = None,
    kv_cache: str | None = None,
) -> str | dict[str, Any]:
    if kv_cache is not None:
        from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

        kv_cache = normalize_kv_cache_mode(kv_cache)
    model_dir = run_res.artifact or find_artifact(run_res.out_dir)
    if model_dir is None:
        from actuator.errors import ActuatorRefusal

        raise ActuatorRefusal(
            f"No trained model artifact found under {run_res.out_dir}; cannot start chat."
        )
    messages = (
        [{"role": "user", "content": prompt}]
        if isinstance(prompt, str)
        else [dict(m) for m in prompt]
    )
    from actuator.adapters.inference.chat import load_chat
    from actuator.cli import chat as chat_cli

    if not compare:
        answer = load_chat(
            str(model_dir),
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
            kv_cache=kv_cache,
            **chat_cli._run_inputs(model_dir),
        )
        return str(answer(messages).get("content", ""))

    other, inputs = chat_cli._original(model_dir) if compare is True else (str(compare), {})
    other_model, revision = chat_cli._where(other)
    settings = {
        "temperature": 0.0 if temperature is None else temperature,
        "max_tokens": max_tokens,
        "thinking": thinking,
        "kv_cache": kv_cache,
    }
    own_inputs = chat_cli._run_inputs(model_dir)
    shared = chat_cli._shared_adapter_compare(
        model_dir, (other_model, revision), False, False, settings, own_inputs, inputs
    )
    if shared is not None:
        answer, base_answer = shared
    else:
        answer = load_chat(str(model_dir), **settings, **own_inputs)
        base_answer = load_chat(other_model, revision=revision, **settings, **inputs)
    return {
        "model": str(answer(messages).get("content", "")),
        "compared": {"model": other, "content": str(base_answer(messages).get("content", ""))},
    }


def _evaluate_harness_sdk(
    model: str | Path,
    data: str | Path | None,
    against: str | Path | None,
    out: str | Path | None,
    strict_gate: bool,
    harness: str,
    opts: Mapping[str, Any],
) -> Any:
    from actuator import Verdict
    from actuator.audit.shipgate import evaluate_harness_ship_gate
    from actuator.errors import ActuatorRefusal
    from actuator.eval.harness_verdict import evaluate_harness_verdict, read_trained_reasoning
    from actuator.harness.contracts import reasoning_control, reasoning_setting

    try:
        asked_effort = reasoning_control(opts["reasoning_effort"])
    except ValueError as exc:
        raise ActuatorRefusal(f"reasoning_effort: {exc}. Nothing was judged.") from None
    k = int(opts["k_attempts"])
    if k < 1:
        raise ActuatorRefusal(
            f"k_attempts must be 1 or more, got {opts['k_attempts']}. Nothing was judged."
        )
    out_dir = Path(out).expanduser() if out is not None else None
    if (
        out_dir is not None
        and out_dir.exists()
        and (not out_dir.is_dir() or any(out_dir.iterdir()))
    ):
        raise ActuatorRefusal(
            (
                f"{out_dir} already holds files; harness evaluation writes into a new or "
                "empty folder and never replaces an existing one. Pass a new out=. Nothing "
                "was judged."
            )
        )

    ef = opts["effort_frontier"]
    arms_arg = opts["effort_frontier_arms"]
    if opts["base_rollouts"] is not None or opts["candidate_rollouts"] is not None:
        if opts["base_rollouts"] is None or opts["candidate_rollouts"] is None:
            raise ActuatorRefusal(
                (
                    "Judging rollouts already made needs both base_rollouts and "
                    "candidate_rollouts. Nothing was judged."
                )
            )
        given = [
            n
            for n, v in (
                ("rollout_runner", opts["rollout_runner"]),
                ("llm_url", opts["llm_url"]),
                ("data", data),
                ("harness_patch", opts["harness_patch"]),
            )
            if v is not None
        ]
        if given:
            raise ActuatorRefusal(
                (
                    f"{', '.join(given)} {'is' if len(given) == 1 else 'are'} not read when "
                    "the rollouts are handed in (base_rollouts and candidate_rollouts): "
                    "nothing is run. Leave them out, or leave the rollouts out to have "
                    "Actuator run them. Nothing was judged."
                )
            )
        arms = (
            dict(arms_arg)
            if arms_arg is not None
            else (dict(ef) if isinstance(ef, Mapping) else None)
        )
        if arms is None and ef not in (None, False, "off"):
            raise ActuatorRefusal(
                f"effort_frontier={ef!r} with rollouts handed in needs the effort arms' rollouts too: pass effort_frontier_arms={{'base_low': [...], ...}}. Nothing was judged."
            )
        report = evaluate_harness_verdict(
            list(opts["base_rollouts"]),
            list(opts["candidate_rollouts"]),
            k_attempts=k,
            effort_frontier_arms=arms,
            trained_reasoning=read_trained_reasoning(model) if Path(str(model)).exists() else None,
            evaluated_reasoning=reasoning_setting(asked_effort),
        )
        gate = evaluate_harness_ship_gate(report, strict=bool(strict_gate))
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "harness_verdict.json").write_text(
                json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
    else:
        if arms_arg is not None or isinstance(ef, Mapping):
            raise ActuatorRefusal(
                (
                    "Effort arms' rollouts go with rollouts handed in (base_rollouts and "
                    "candidate_rollouts). To have Actuator run the effort comparison, pass "
                    "effort_frontier='full'. Nothing was judged."
                )
            )
        frontier = (
            "off" if ef in (None, False) else ("full" if ef is True else str(ef).strip().lower())
        )
        if frontier not in ("off", "full"):
            raise ActuatorRefusal(
                (
                    f"effort_frontier={ef!r} is not supported; pass 'off' or 'full' (also "
                    "judge both models at low and at high reasoning effort). Nothing was "
                    "judged."
                )
            )
        if data is None or not str(data).strip():
            raise ActuatorRefusal(
                (
                    "evaluate(..., harness=NAME) needs the tasks: data=harbor:<owner/repo> "
                    "or a local Harbor task folder. Nothing was judged."
                )
            )
        if against is None or not str(against).strip():
            raise ActuatorRefusal(
                (
                    "evaluate(..., harness=NAME) judges the model against its original: pass "
                    "against=<the original model (a model folder or owner/name)>. Nothing "
                    "was judged."
                )
            )
        from actuator.eval.cli import judge_in_harness

        created_tmp = out_dir is None
        target = Path(tempfile.mkdtemp(prefix="actuator-harness-eval-")) if created_tmp else out_dir
        try:
            report, gate, _, _ = judge_in_harness(
                str(model),
                against=str(against),
                dataset=str(data),
                harness=str(harness),
                out=target,
                k_attempts=k,
                effort_frontier=frontier,
                reasoning_effort=asked_effort,
                llm_url=opts["llm_url"],
                harness_patch=opts["harness_patch"],
                strict_gate=bool(strict_gate),
                bridge=opts["rollout_runner"],
            )
        except BaseException:
            if created_tmp:
                with contextlib.suppress(OSError):
                    target.rmdir()
            raise
    p_text = f"p={report.p_value:.4g}" if report.p_value is not None else "p=n/a"
    summary = (
        f"Harness ({harness}) {report.verdict}: avg@{report.k_attempts} "
        f"{report.base_avg_at_k:.3f} -> {report.candidate_avg_at_k:.3f} (delta "
        f"{report.delta_avg_at_k:+.3f}, {p_text})"
    ) + (f". Warning: {report.reasoning_warning}" if report.reasoning_warning else "")
    return Verdict(
        status=report.verdict,
        certified=bool(gate.certified),
        blocks_export=bool(gate.blocks_export),
        summary=summary,
        raw={**report.to_dict(), "ship_gate": gate.as_dict()},
    )


def evaluate_sdk(
    model: str | Path,
    data: str | Path | None,
    *,
    against: str | Path | None,
    evals: Sequence[str] | str | None,
    out: str | Path | None,
    strict_gate: bool,
    harness: str | None,
    options: Mapping[str, Any],
) -> Any:
    from actuator import Verdict
    from actuator.errors import ActuatorRefusal

    opts = extract_options("evaluate", _EVAL_DEFAULTS, options)
    if harness is not None:
        unread = [
            n
            for n, v in (
                ("evals", evals),
                ("device", opts["device"]),
                ("dtype", opts["dtype"]),
                ("batch_size", opts["batch_size"]),
            )
            if v is not None
        ]
        if unread:
            raise ActuatorRefusal(
                (
                    f"{', '.join(unread)} {'is' if len(unread) == 1 else 'are'} not read with "
                    "harness=NAME: the tasks are data=harbor:<owner/repo> (or a local task "
                    "folder), and the models are served to the harness. Leave "
                    f"{'it' if len(unread) == 1 else 'them'} out. Nothing was judged."
                )
            )
        return _evaluate_harness_sdk(model, data, against, out, strict_gate, harness, opts)
    if opts["reasoning_effort"] is not None:
        raise ActuatorRefusal(
            (
                "reasoning_effort goes with harness=NAME: it sets the reasoning setting "
                "harness rollouts are judged at. Leave it out, or pass harness=NAME. Nothing "
                "was judged."
            )
        )

    from actuator.eval.judge import judge_model, measure_model

    if evals is None:
        eval_list = (
            []
            if (opts["redteam"] or opts["redteam_pack"] is not None)
            else (["heldout"] if data is not None else ["format-invariants"])
        )
    elif isinstance(evals, str):
        eval_list = [tok.strip() for tok in evals.split(",") if tok.strip()]
    else:
        eval_list = [tok.strip() for item in evals for tok in str(item).split(",") if tok.strip()]

    if (
        bool(opts["redteam"])
        or opts["redteam_pack"] is not None
        or "safety" in eval_list
        or "epistemic" in eval_list
    ):
        from actuator.eval import cli as eval_cli

        target_out = (
            Path(out) if out is not None else Path(tempfile.mkdtemp(prefix="actuator-eval-"))
        )
        ns = argparse.Namespace(
            artifact=str(model),
            evals=eval_list,
            data=str(data) if data is not None else None,
            against=str(against) if against is not None else None,
            out=str(target_out),
            tokenizer=None,
            device=opts["device"],
            dtype=opts["dtype"],
            max_new_tokens=24,
            chat_template=False,
            batch_size=opts["batch_size"],
            strict_gate=strict_gate,
            redteam=bool(opts["redteam"]),
            redteam_pack=str(opts["redteam_pack"]) if opts["redteam_pack"] is not None else None,
            attacker=opts["attacker"],
            judge=opts["judge"],
            json=False,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            eval_cli.run(ns)
        return Verdict.from_receipt(read_receipt_safe(target_out))

    data_str = str(data) if data is not None else None
    if against is not None:
        target_out = (
            Path(out) if out is not None else Path(tempfile.mkdtemp(prefix="actuator-eval-"))
        )
        result_dir = judge_model(
            str(model),
            str(against),
            evals=eval_list,
            data=data_str,
            out=str(target_out),
            strict_gate=strict_gate,
        )
        return Verdict.from_receipt(read_receipt_safe(Path(result_dir)))
    return measure_model(
        str(model),
        evals=eval_list,
        data=data_str,
        device=opts["device"],
        dtype=opts["dtype"],
        batch_size=opts["batch_size"],
    )


def export_sdk(artifact: str | Path, out: str | Path, options: Mapping[str, Any]) -> Any:
    from actuator import ExportResult
    from actuator.cli import artifact as artifact_cli

    opts = extract_options("export", _EXPORT_DEFAULTS, options)
    gguf_val = opts["gguf"]
    gguf_enabled = bool(gguf_val)
    effective_quant = (
        gguf_val.strip()
        if isinstance(gguf_val, str) and gguf_val.strip() and opts["quant"] is None
        else opts["quant"]
    )
    torchao_arg = (
        ""
        if opts["torchao"] is True
        else (opts["torchao"] if isinstance(opts["torchao"], str) else None)
    )
    fmt = next(
        (
            name
            for name, active in (
                ("harness_patch", opts["harness_patch"]),
                ("bundle", opts["bundle"]),
                ("gguf", gguf_enabled),
                ("merged", opts["merged"]),
                ("torchao", torchao_arg is not None),
                ("vllm", bool(opts["vllm"])),
                ("mlx", opts["mlx"]),
                ("adapter", opts["adapter"]),
            )
            if active
        ),
        "gguf",
    )
    if not any(
        (
            gguf_enabled,
            opts["merged"],
            torchao_arg is not None,
            bool(opts["vllm"]),
            opts["mlx"],
            opts["adapter"],
            opts["bundle"],
            opts["harness_patch"],
        )
    ):
        gguf_enabled = True
    str_keys = (
        "target_vram",
        "allocation",
        "kv_quant",
        "cpu_moe",
        "calibration_data",
        "eval_data",
        "trim_vocab",
    )
    ns_fields = {
        **opts,
        "artifact": str(artifact),
        "gguf": gguf_enabled,
        "torchao": torchao_arg,
        "quant": effective_quant,
        "out": str(out),
    }
    for k in str_keys:
        if ns_fields[k] is not None:
            ns_fields[k] = str(ns_fields[k])
    code = artifact_cli.export(argparse.Namespace(**ns_fields))
    out_path = Path(out)
    return ExportResult(
        path=out_path, format=fmt, files=list_output_files(out_path), exit_code=code
    )


def _resolve_compat_block_name(name: str, compat: Any) -> str | None:
    cleaned = name.strip()
    for cand in (
        cleaned,
        cleaned.lower(),
        cleaned.lower().replace("_", "-"),
        cleaned.lower().replace("-", "_"),
    ):
        if cand in compat.BLOCKS:
            return cand
    return None


def _traits_from_model_arg(model_arg: Any, *, allow_hub: bool, compat: Any) -> dict[str, Any]:
    mt = compat.inspect_model_traits(model_arg, allow_hub=allow_hub)
    out: dict[str, Any] = {}
    if getattr(mt, "model_type", None):
        out["arch"] = mt.model_type
    if (
        getattr(mt, "config_loaded", False)
        and not getattr(mt, "offline_missing", False)
        and getattr(mt, "artifact_kind", None) != "gguf"
    ):
        out["is_moe"] = bool(getattr(mt, "is_moe", False))
    return out


def _validate_sequence_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    call_kw = dict(kwargs)
    hw = call_kw.pop("hardware", None)
    for harness_only in ("strict_unshipped", "has_reflection_lm", "check_task_sets"):
        call_kw.pop(harness_only, None)
    if hw is not None and "machine" not in call_kw:
        from actuator.recipes.hardware import Machine

        if isinstance(hw, Machine):
            call_kw["machine"] = hw
        elif isinstance(hw, Mapping):
            kind = str(hw.get("kind") or hw.get("device") or "cpu").strip().lower()
            kind = "cuda" if kind == "gpu" else kind
            raw_cc = (
                hw.get("compute_capability")
                if hw.get("compute_capability") is not None
                else hw.get("sm")
            )
            cc: tuple[int, int] | None = None
            if isinstance(raw_cc, (tuple, list)) and len(raw_cc) == 2:
                cc = (int(raw_cc[0]), int(raw_cc[1]))
            elif isinstance(raw_cc, int) and not isinstance(raw_cc, bool):
                cc = (raw_cc // 10, raw_cc % 10) if raw_cc >= 10 else (raw_cc, 0)
            gpu_count = int(
                hw.get("gpu_count")
                or hw.get("gpus")
                or hw.get("num_gpus")
                or (1 if kind == "cuda" else 0)
            )
            call_kw["machine"] = Machine(
                kind=kind,
                gpu_ids=tuple(f"GPU-{i}" for i in range(gpu_count)) if kind == "cuda" else (),
                card_compute_cap=tuple(cc for _ in range(gpu_count)) if kind == "cuda" else (),
            )
    return call_kw


def _compat_for_str_or_path(
    target: str | Path, kwargs: Mapping[str, Any], compat: Any, stages: Any
) -> Any:
    from actuator.errors import ActuatorRefusal

    raw_str = str(target)
    candidate = Path(str(target)).expanduser()
    if isinstance(target, str) and not candidate.is_file():
        block_name = _resolve_compat_block_name(target, compat)
        norm_block = getattr(compat, "_normalize_block", lambda _n: None)(target)
        if block_name is not None and not (
            norm_block is not None and any(k in kwargs for k in _CHAIN_KWARGS)
        ):
            call_kw = dict(kwargs)
            traits = call_kw.pop("traits", None)
            model_arg = call_kw.pop("model", None)
            allow_hub = bool(call_kw.pop("allow_hub", False))
            if traits is None:
                if model_arg is not None:
                    traits = compat.inspect_model_traits(model_arg, allow_hub=allow_hub)
                else:
                    contract = compat.BLOCKS[block_name]
                    traits = compat.ModelTraits(
                        source="<unspecified>",
                        artifact_kind="hf-16bit"
                        if "hf-16bit" in contract.accepts
                        else sorted(contract.accepts)[0],
                    )
            return compat.validate_block(block_name, traits, **call_kw)
        if norm_block is not None:
            call_kw = dict(kwargs)
            allow_hub = bool(call_kw.pop("allow_hub", False))
            model_arg = call_kw.pop("model", None)
            if model_arg is not None and "model_traits" not in call_kw:
                call_kw["model_traits"] = _traits_from_model_arg(
                    model_arg, allow_hub=allow_hub, compat=compat
                )
            return compat.validate_transform_chain([target], **call_kw)

    recipe_path: Path | None = candidate if candidate.is_file() else None
    if recipe_path is None and isinstance(target, str):
        from actuator.recipes.catalog import fetch_catalog

        try:
            recipe_path = fetch_catalog(raw_str)
        except ActuatorRefusal as exc:
            raise ActuatorRefusal(
                f"Unknown block name, recipe path, or catalog ID {raw_str!r}. {exc}"
            ) from None
    if recipe_path is None:
        raise ActuatorRefusal(
            (
                f"Recipe file not found: {raw_str!r}. Pass a registered block name, an "
                "existing YAML/TOML recipe path, or a catalog recipe ID."
            )
        )
    import tomllib
    import yaml

    try:
        raw_text = recipe_path.read_text(encoding="utf-8")
        doc = (
            tomllib.loads(raw_text)
            if recipe_path.suffix.lower() == ".toml"
            else yaml.safe_load(raw_text)
        )
    except Exception as exc:
        raise ActuatorRefusal(f"Could not parse recipe {recipe_path}: {exc}") from None
    if not isinstance(doc, Mapping):
        raise ActuatorRefusal(f"Recipe file {recipe_path} did not parse to a YAML/TOML mapping.")
    if stages.is_stages_pipeline_document(doc):
        return compat.validate_sequence(doc, **_validate_sequence_kwargs(kwargs))
    if stages.is_pipeline_document(doc) or any(k in kwargs for k in _HARNESS_COMPAT_KWARGS):
        return compat.check_compatibility(doc, **kwargs)
    call_kw = dict(kwargs)
    call_kw.pop("allow_hub", None)
    return compat.validate_recipe_compatibility(doc, **call_kw)


def check_compatibility_sdk(target: Any, kwargs: Mapping[str, Any]) -> Any:
    from actuator.recipes import compat, stages

    if target is None and "format" in kwargs:
        fn = getattr(compat, "validate_export_compatibility", None)
        if fn is not None:
            call_kw = dict(kwargs)
            call_kw.pop("allow_hub", None)
            return fn(**call_kw)
        raise TypeError("validate_export_compatibility is unavailable on this compat module.")
    if isinstance(target, stages.PipelineRecipe) or (
        isinstance(target, Mapping) and stages.is_pipeline_document(target)
    ):
        return compat.check_compatibility(target, **kwargs)
    if isinstance(target, Mapping) and stages.is_stages_pipeline_document(target):
        return compat.validate_sequence(target, **_validate_sequence_kwargs(kwargs))
    if (
        target is not None
        and not isinstance(target, (str, Path))
        and any(k in kwargs for k in _HARNESS_COMPAT_KWARGS)
    ):
        return compat.check_compatibility(target, **kwargs)
    if isinstance(target, Sequence) and not isinstance(target, (str, bytes)):
        fn = getattr(compat, "validate_transform_chain", None)
        if fn is not None:
            call_kw = dict(kwargs)
            allow_hub = bool(call_kw.pop("allow_hub", False))
            model_arg = call_kw.pop("model", None)
            if model_arg is not None and "model_traits" not in call_kw:
                call_kw["model_traits"] = _traits_from_model_arg(
                    model_arg, allow_hub=allow_hub, compat=compat
                )
            return fn(target, **call_kw)
    if isinstance(target, (str, Path)):
        return _compat_for_str_or_path(target, kwargs, compat, stages)
    if target is not None:
        fn = getattr(compat, "validate_recipe_compatibility", None)
        if fn is not None:
            call_kw = dict(kwargs)
            call_kw.pop("allow_hub", None)
            return fn(target, **call_kw)
    raise TypeError(
        (
            "check_compatibility expects a sequence of block names, a block name, a "
            "recipe/pipeline path/catalog ID/dict, or format=... kwargs."
        )
    )
