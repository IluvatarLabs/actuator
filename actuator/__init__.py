"""Actuator: fine-tune a language model on your own data and find out whether it got better.

Top-level Python SDK wrapping the exact same recipe builder and single-process
training + Verdict pipeline as the CLI:

    import actuator

    run = actuator.train(
        data="my-data.jsonl",
        model="Qwen/Qwen3-4B",
        preset="balanced",
        eval_mode="fast",
        out="runs/my-run",
        overwrite=True,
    )
    print(run.verdict.status, run.verdict.summary)

All heavy dependencies (PyTorch, Transformers, TRL, PEFT, datasets) stay lazily
imported so ``import actuator`` is fast and zero-torch.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "ControlConfig",
    "ExportResult",
    "LongContextClient",
    "LongContextConfig",
    "RunResult",
    "Verdict",
    "__version__",
    "abliterate",
    "attach_control",
    "check_compatibility",
    "compress",
    "compress_draft_head",
    "compress_gguf",
    "compress_prune",
    "compress_recover",
    "compress_rotate",
    "compress_search",
    "detect_local_clis",
    "diff",
    "eval",
    "evaluate",
    "export",
    "merge",
    "patch_chunked_moe_mlp",
    "run",
    "run_pipeline",
    "steer",
    "train",
    "unpatch_chunked_moe_mlp",
]


@dataclass(frozen=True)
class Verdict:
    """Structured Before/After Verdict for a trained or evaluated model."""

    status: str
    """``improved`` | ``held`` | ``inconclusive`` | ``regressed`` | ``generation_warning`` | ``not_evaluated`` | ``dry_run``."""

    certified: bool = False
    blocks_export: bool = False
    summary: str = ""
    samples: tuple[dict[str, Any], ...] = ()
    checks: tuple[dict[str, Any], ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_receipt(cls, receipt: Mapping[str, Any] | None) -> Verdict:
        """Build a :class:`Verdict` from a run's ``receipt.json`` mapping."""
        if not receipt:
            return cls(status="not_evaluated", summary="No evaluation receipt recorded.")
        gate = dict(receipt.get("ship_gate") or {})
        checks = tuple(dict(c) for c in (gate.get("checks") or ()))
        status = str(gate.get("verdict") or _derive_verdict_status(gate, checks))
        certified = bool(gate.get("certified", False))
        blocks_export = bool(gate.get("blocks_export", False))
        summary = str(gate.get("reason") or "")
        heldout = dict(receipt.get("heldout") or {})
        # The held-out block keeps its greedy replies under "examples" (eval/heldout.py).
        raw_samples = heldout.get("examples") or ()
        samples = tuple(dict(s) for s in raw_samples if isinstance(s, Mapping))
        return cls(
            status=status,
            certified=certified,
            blocks_export=blocks_export,
            summary=summary,
            samples=samples,
            checks=checks,
            raw=dict(gate),
        )


def _derive_verdict_status(gate: Mapping[str, Any], checks: Sequence[Mapping[str, Any]]) -> str:
    raw_status = str(gate.get("status") or "").lower()
    if raw_status == "generation_warning":
        return "generation_warning"
    if raw_status in ("blocked", "regressed") or any(
        c.get("verdict") == "regressed" for c in checks
    ):
        return "regressed"
    if any(c.get("verdict") == "generation_warning" for c in checks):
        return "generation_warning"
    if any(c.get("improved") for c in checks):
        return "improved"
    if raw_status == "certified":
        return "held"
    if raw_status in ("indeterminate", "inconclusive"):
        return "inconclusive"
    if raw_status == "not_applicable":
        return "not_evaluated"
    return raw_status or "not_evaluated"


@dataclass(frozen=True)
class ExportResult:
    """Result returned by :func:`export` and :meth:`RunResult.export`."""

    path: Path
    format: str
    files: tuple[str, ...] = ()
    digest: str | None = None
    exit_code: int = 0


@dataclass
class RunResult:
    """Result handle returned by :func:`train`, :func:`run`, :func:`merge`, and :func:`abliterate`."""

    out_dir: Path
    exit_code: int
    verdict: Verdict
    artifact: Path | None = None
    recipe: str | None = None
    receipt: dict[str, Any] | None = None

    def explain(self) -> dict[str, Any]:
        """Compile and return the structured brief JSON for this run directory."""
        from actuator.audit import narrate

        return narrate.compile_brief(self.out_dir).as_dict()

    def chat(
        self,
        prompt: str | Sequence[Mapping[str, Any]],
        *,
        compare: str | bool | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
    ) -> str | dict[str, Any]:
        """Generate a reply from this run's trained model (or compare against its base)."""
        model_dir = self.artifact or _find_artifact(self.out_dir)
        if model_dir is None:
            from actuator.errors import ActuatorRefusal

            raise ActuatorRefusal(
                f"No trained model artifact found under {self.out_dir}; cannot start chat."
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
                **chat_cli._run_inputs(model_dir),
            )
            reply = answer(messages)
            return str(reply.get("content", ""))

        if compare is True:
            other, inputs = chat_cli._original(model_dir)
        else:
            other, inputs = str(compare), {}
        other_model, revision = chat_cli._where(other)
        eff_temp = 0.0 if temperature is None else temperature
        settings = {"temperature": eff_temp, "max_tokens": max_tokens, "thinking": thinking}
        own_inputs = chat_cli._run_inputs(model_dir)
        shared = chat_cli._shared_adapter_compare(
            model_dir,
            (other_model, revision),
            False,
            False,
            settings,
            own_inputs,
            inputs,
        )
        if shared is not None:
            answer, base_answer = shared
        else:
            answer = load_chat(str(model_dir), **settings, **own_inputs)
            base_answer = load_chat(
                other_model,
                revision=revision,
                **settings,
                **inputs,
            )
        reply = answer(messages)
        base_reply = base_answer(messages)
        return {
            "model": str(reply.get("content", "")),
            "compared": {"model": other, "content": str(base_reply.get("content", ""))},
        }

    def export(
        self,
        *,
        out: str | Path,
        gguf: bool | str | None = None,
        quant: str | None = None,
        imatrix: bool = False,
        ollama: str | None = None,
        ollama_replace: bool = False,
        merged: bool = False,
        torchao: str | bool | None = None,
        vllm: str | None = None,
        mlx: bool = False,
        q_bits: int | None = None,
        adapter: bool = False,
        no_judge: bool = False,
        export_anyway: bool = False,
        converter: str | None = None,
        target_vram: str | int | None = None,
        max_kld: float | None = None,
        alloc_mode: str = "imatrix",
        allocation: str | Path | None = None,
        context: int | None = None,
        kv_quant: str | int | None = None,
        cpu_moe: str | int | None = None,
        calibration_mode: str = "full",
        calibration_data: str | Path | None = None,
        calibration_mix: float = 0.3,
        eval_data: str | Path | None = None,
        prune_experts: int | None = None,
        trim_vocab: str | int | None = None,
        allow_unverified: bool = False,
        allow_custom_runtime: bool = False,
        no_nextn: bool = False,
        mtp: bool = False,
        pre_transform: str = "none",
        algorithm: str = "rtn",
        block_size: int | None = None,
        mlx_method: str = "convert",
        q_mode: str = "affine",
        q_group_size: int | None = None,
        quant_predicate: str | None = None,
        target_bpw: float | None = None,
        dwq_cache_targets: bool | None = None,
        verbose: bool = False,
    ) -> ExportResult:
        """Export this run's trained model to GGUF/Ollama, merged 16-bit, vLLM, MLX, torchao, or adapter."""
        artifact = self.artifact or _find_artifact(self.out_dir, self.receipt)
        if artifact is None:
            from actuator.errors import ActuatorRefusal

            raise ActuatorRefusal(
                f"No exportable model directory found under {self.out_dir}."
            )
        return export(
            artifact,
            out=out,
            gguf=gguf,
            quant=quant,
            imatrix=imatrix,
            ollama=ollama,
            ollama_replace=ollama_replace,
            merged=merged,
            torchao=torchao,
            vllm=vllm,
            mlx=mlx,
            q_bits=q_bits,
            adapter=adapter,
            no_judge=no_judge,
            export_anyway=export_anyway,
            converter=converter,
            target_vram=target_vram,
            max_kld=max_kld,
            alloc_mode=alloc_mode,
            allocation=allocation,
            context=context,
            kv_quant=kv_quant,
            cpu_moe=cpu_moe,
            calibration_mode=calibration_mode,
            calibration_data=calibration_data,
            calibration_mix=calibration_mix,
            eval_data=eval_data,
            prune_experts=prune_experts,
            trim_vocab=trim_vocab,
            allow_unverified=allow_unverified,
            allow_custom_runtime=allow_custom_runtime,
            no_nextn=no_nextn,
            mtp=mtp,
            pre_transform=pre_transform,
            algorithm=algorithm,
            block_size=block_size,
            mlx_method=mlx_method,
            q_mode=q_mode,
            q_group_size=q_group_size,
            quant_predicate=quant_predicate,
            target_bpw=target_bpw,
            dwq_cache_targets=dwq_cache_targets,
            verbose=verbose,
        )


DISTRIBUTION = "actuator-train"
"""This product's name on the package index. A distribution named ``actuator`` there is another
project, so its version is never read as this one's."""


def version() -> str | None:
    """This product's version: its installed distribution's (:data:`DISTRIBUTION`), else, where
    Actuator runs in place from its checkout, that checkout's own ``pyproject.toml``; ``None``
    where neither says."""
    import importlib.metadata

    try:
        return importlib.metadata.version(DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        pass
    import tomllib

    try:
        project = tomllib.loads(
            (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
        ).get("project") or {}
    except (OSError, ValueError):
        return None
    found = project.get("version") if project.get("name") == DISTRIBUTION else None
    return found if isinstance(found, str) else None


def _find_artifact(out_dir: Path, receipt: Mapping[str, Any] | None = None) -> Path | None:
    resolved_receipt = receipt if receipt is not None else _read_receipt_safe(out_dir)
    if isinstance(resolved_receipt, Mapping):
        export_block = resolved_receipt.get("export")
        if isinstance(export_block, Mapping) and export_block.get("path"):
            exported = Path(str(export_block["path"]))
            if exported.exists():
                return exported
    for candidate in (
        out_dir / "export-adapter",
        out_dir / "export-native",
        out_dir / "adapter",
        out_dir / "model",
        out_dir / "export-native.scoring",
    ):
        if candidate.is_dir():
            return candidate
    return None


def _read_receipt_safe(out_dir: Path) -> dict[str, Any] | None:
    receipt_path = out_dir / "receipt.json"
    if not receipt_path.is_file():
        return None
    try:
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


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


def _split_eval_mode_and_judge(
    eval_mode: str | None, judge: str | None
) -> tuple[str, str | None]:
    if eval_mode is None:
        return "fast", judge
    text = str(eval_mode).strip()
    if text.startswith("judge:"):
        parsed_judge = text.removeprefix("judge:").strip()
        if not parsed_judge:
            from actuator.errors import ActuatorRefusal

            raise ActuatorRefusal("eval_mode='judge:<model>' requires a non-empty model name.")
        return "fast", judge or parsed_judge
    return text, judge


def _result_from_pipeline(
    result: Any,
    *,
    out_dir: Path,
    recipe_text: str | None = None,
) -> RunResult:
    if isinstance(result, RunResult):
        return result
    receipt = getattr(result, "receipt", None)
    if receipt is None:
        receipt = _read_receipt_safe(out_dir)
    artifact = (
        getattr(result, "artifact", None)
        or getattr(result, "artifact_path", None)
        or getattr(result, "export_path", None)
    )
    artifact_path = Path(artifact) if artifact is not None else _find_artifact(out_dir, receipt)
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


def train(
    data: str | Path | Sequence[str | Path] | None = None,
    *,
    model: str | None = None,
    goal: str | None = None,
    method: str | None = None,
    engine: str | None = None,  # None: the engine `actuator train` picks for this computer
    preset: str = "balanced",
    eval_mode: str = "fast",
    strict_gate: bool = False,
    export_mode: str | None = None,
    canary: bool | str | Sequence[str] = False,
    safety_canary: bool = False,
    preserve_safety: bool = False,
    safety_data: str | Path | None = None,
    judge: str | None = None,
    control: Any = None,
    preserve_kl: float | None = None,
    replay_mix: str | float | None = None,
    adaptive_kl: float | None = None,
    adaptive_kl_ema: float | None = None,
    adaptive_kl_factor: float | None = None,
    agem: bool = False,
    early_stop: bool = False,
    out: str | Path | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    gpus: int = 1,
    fsdp_offload: bool = False,
    full_finetuning: bool = False,
    reward: str | None = None,
    teacher: str | None = None,
    columns: Mapping[str, str] | str | None = None,
    mix_weights: Sequence[float] | str | None = None,
    dev: float | None = None,
    unseen: float | None = None,
    es_population: int | None = None,
    es_sigma: float | None = None,
    es_alpha: float | None = None,
    es_antithetic: bool | None = None,
    es_no_antithetic: bool = False,
    es_lora: bool = False,
    es_backend: str | None = None,
    es_master_weights: str | None = None,
    es_batch_size: int | None = None,
    es_reward_shaping: str | None = None,
    es_max_tokens: int | None = None,
    verbose: bool = False,
    **overrides: Any,
) -> RunResult:
    """Fine-tune a model on ``data`` and return a :class:`RunResult` with its Before/After Verdict.

    Invokes the exact same recipe compilation and single-process training pipeline as
    ``actuator train``. Set ``dry_run=True`` for a strictly read-only preview with zero
    disk writes.
    """
    from actuator.cli import _main as cli_main
    from actuator.eval.spec import normalize_canary_suites

    if data is None:
        sources: list[str] = []
    elif isinstance(data, (str, Path)):
        sources = [str(data)]
    else:
        sources = [str(d) for d in data]
    resolved_eval, resolved_judge = _split_eval_mode_and_judge(eval_mode, judge)
    resolved_control = _normalize_control(
        control,
        preserve_kl=preserve_kl,
        replay_mix=replay_mix,
        adaptive_kl=adaptive_kl,
        agem=agem,
    )

    argv: list[str] = ["train", *sources]
    if model is not None:
        argv += ["--model", str(model)]
    if goal is not None:
        argv += ["--goal", str(goal)]
    if method is not None:
        argv += ["--method", str(method)]
    if preset:
        argv += ["--recipe", str(preset)]
    if engine:
        argv += ["--engine", str(engine)]
    if resolved_judge:
        argv += ["--eval", f"judge:{resolved_judge}"]
    else:
        argv += ["--eval", resolved_eval]
    if strict_gate:
        argv.append("--strict-gate")
    if export_mode is not None:
        argv += ["--export", str(export_mode)]
    canary_suites = normalize_canary_suites(canary)
    if canary_suites:
        argv.append(
            "--canary"
            if canary_suites == ("general",)
            else f"--canary={','.join(canary_suites)}"
        )
    if safety_canary:
        argv.append("--safety-canary")
    if preserve_safety:
        argv.append("--preserve-safety")
    if safety_data is not None:
        argv += ["--safety-data", str(safety_data)]
    if overwrite:
        argv.append("--overwrite")
    if out is not None:
        argv += ["--out", str(out)]
    if dry_run:
        argv.append("--dry-run")
    if gpus != 1:
        argv += ["--gpus", str(gpus)]
    if fsdp_offload:
        argv.append("--fsdp-offload")
    if full_finetuning:
        argv.append("--full-finetuning")
    if reward is not None:
        argv += ["--reward", str(reward)]
    if teacher is not None:
        argv += ["--teacher", str(teacher)]
    if columns is not None:
        col_str = (
            ",".join(f"{k}={v}" for k, v in columns.items())
            if isinstance(columns, Mapping)
            else str(columns)
        )
        argv += ["--columns", col_str]
    if mix_weights is not None:
        w_str = (
            mix_weights
            if isinstance(mix_weights, str)
            else ",".join(str(w) for w in mix_weights)
        )
        argv += ["--mix-weights", w_str]
    if dev is not None:
        argv += ["--dev", str(dev)]
    if unseen is not None:
        argv += ["--unseen", str(unseen)]
    if preserve_kl is not None:
        argv += ["--preserve-kl", str(preserve_kl)]
    if replay_mix is not None:
        argv += ["--replay-mix", str(replay_mix)]
    if adaptive_kl is not None:
        argv += ["--adaptive-kl", str(adaptive_kl)]
    if adaptive_kl_ema is not None:
        argv += ["--adaptive-kl-ema", str(adaptive_kl_ema)]
    if adaptive_kl_factor is not None:
        argv += ["--adaptive-kl-factor", str(adaptive_kl_factor)]
    if agem:
        argv.append("--agem")
    if early_stop:
        argv.append("--early-stop")
    if es_population is not None:
        argv += ["--es-population", str(es_population)]
    if es_sigma is not None:
        argv += ["--es-sigma", str(es_sigma)]
    if es_alpha is not None:
        argv += ["--es-alpha", str(es_alpha)]
    if es_no_antithetic or es_antithetic is False:
        argv.append("--es-no-antithetic")
    if es_lora:
        argv.append("--es-lora")
    if es_backend is not None:
        argv += ["--es-backend", str(es_backend)]
    if es_master_weights is not None:
        argv += ["--es-master-weights", str(es_master_weights)]
    if es_batch_size is not None:
        argv += ["--es-batch-size", str(es_batch_size)]
    if es_reward_shaping is not None:
        argv += ["--es-reward-shaping", str(es_reward_shaping)]
    if es_max_tokens is not None:
        argv += ["--es-max-tokens", str(es_max_tokens)]
    if verbose:
        argv.append("--verbose")

    # Apply any additional keyword overrides matching CLI flags (e.g. steps=50, learning_rate=1e-4)
    parser = cli_main.build_parser()
    for key, val in overrides.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(val, bool):
            argv.append(flag if val else "--no-" + key.replace("_", "-"))
        elif isinstance(val, (dict, list)):
            argv += [flag, json.dumps(val)]
        elif val is not None:
            argv += [flag, str(val)]

    parsed = parser.parse_args(argv)
    if resolved_control is not None:
        parsed.control = resolved_control

    if dry_run:
        preview: dict[str, Any] = dict.fromkeys(
            ("recipe", "settings", "split", "command", "out", "estimate", "refused")
        )
        with contextlib.redirect_stdout(io.StringIO()):
            code = cli_main._train(parsed, preview)
        out_path = Path(preview.get("out") or out or "runs/dry-run")
        return RunResult(
            out_dir=out_path,
            exit_code=code,
            verdict=Verdict(status="dry_run", summary="Read-only dry run; nothing was trained."),
            artifact=None,
            recipe=preview.get("recipe"),
            receipt=None,
        )

    code = cli_main._train(parsed)
    out_path = Path(getattr(parsed, "claimed", None) or parsed.out or out or "runs")
    receipt = _read_receipt_safe(out_path)
    recipe_file = out_path / "recipe.yaml"
    recipe_text = recipe_file.read_text(encoding="utf-8") if recipe_file.is_file() else None
    return RunResult(
        out_dir=out_path,
        exit_code=code,
        verdict=Verdict.from_receipt(receipt),
        artifact=_find_artifact(out_path, receipt),
        recipe=recipe_text,
        receipt=receipt,
    )


def run(
    recipe: str | Path | Mapping[str, Any] | Any,
    *,
    out: str | Path | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    eval_mode: str | None = None,
    strict_gate: bool | None = None,
    export_mode: str | None = None,
    canary: bool | str | Sequence[str] | None = None,
    safety_canary: bool = False,
    preserve_safety: bool = False,
    judge: str | None = None,
    gpus: int = 1,
    fsdp_offload: bool = False,
    verbose: bool = False,
    **overrides: Any,
) -> RunResult:
    """Execute a YAML recipe path, catalog ID, dict, or ``ApplianceRecipe`` end-to-end."""
    from actuator.cli import _main as cli_main
    from actuator.cli import launch

    resolved_eval, resolved_judge = (
        _split_eval_mode_and_judge(eval_mode, judge) if eval_mode is not None else (None, judge)
    )

    # Direct in-process fast path when passed a recipe object and single-GPU non-strict run
    if not isinstance(recipe, (str, Path, Mapping)):
        runner = launch._pipeline_runner()
        if runner is not None and gpus == 1 and resolved_eval != "strict":
            active_recipe = recipe
            if preserve_safety:
                from actuator.recipes.schema import merge_control

                merged_ctrl = merge_control(
                    getattr(active_recipe, "control", None),
                    {"enabled": True, "preserve": {"safety_anchor": True}},
                )
                active_recipe = active_recipe.model_copy(update={"control": merged_ctrl})
            if resolved_eval == "none" and (safety_canary or preserve_safety):
                from actuator.errors import ActuatorRefusal
                from actuator.eval.spec import eval_unscored

                flag = "--safety-canary" if safety_canary else "--preserve-safety"
                refusal = eval_unscored(
                    "safety calibration check",
                    flag,
                    "none",
                    "eval_mode='none'",
                    leave_mode="Use eval_mode='fast' or 'strict'",
                    leave_check=f"omit {flag}",
                )
                if refusal is not None:
                    raise ActuatorRefusal(f"{refusal} Nothing was written.", code="canary_unscored")
            target_out = Path(out) if out is not None else Path(getattr(active_recipe, "report", "runs/run"))
            res = runner(
                active_recipe,
                out_dir=target_out,
                overwrite=overwrite,
                dry_run=dry_run,
                eval_mode=resolved_eval,
                strict_gate=strict_gate,
                export_mode=export_mode,
                canary=canary,
                safety_audit=(True if (safety_canary or preserve_safety) else None),
                judge=resolved_judge,
            )
            return _result_from_pipeline(res, out_dir=target_out)

    # Resolve path, catalog ID, or mapping to a YAML file for unified CLI/pipeline execution
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        if isinstance(recipe, Mapping):
            temp_dir = tempfile.TemporaryDirectory(prefix="actuator-sdk-recipe-")
            recipe_path = Path(temp_dir.name) / "recipe.yaml"
            # JSON is valid YAML 1.2 (keeps actuator/__init__.py stdlib-only!)
            payload = {**dict(recipe), **overrides}
            recipe_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        else:
            candidate = Path(str(recipe))
            if candidate.is_file():
                recipe_path = candidate
            else:
                # Allow passing a catalog id like "sft/qwen3-4b-qlora"
                _, catalog_yaml = cli_main._fetch_catalog_text(str(recipe))
                temp_dir = tempfile.TemporaryDirectory(prefix="actuator-sdk-catalog-")
                recipe_path = Path(temp_dir.name) / "recipe.yaml"
                recipe_path.write_text(catalog_yaml, encoding="utf-8")

        argv: list[str] = ["run", str(recipe_path)]
        if out is not None:
            argv += ["--out", str(out)]
        if overwrite:
            argv.append("--overwrite")
        if dry_run:
            argv.append("--dry-run")
        if resolved_judge:
            argv += ["--eval", f"judge:{resolved_judge}"]
        elif resolved_eval is not None:
            argv += ["--eval", resolved_eval]
        if strict_gate:
            argv.append("--strict-gate")
        if export_mode is not None:
            argv += ["--export", str(export_mode)]
        if canary:
            from actuator.eval.spec import normalize_canary_suites

            c_suites = normalize_canary_suites(canary)
            if c_suites:
                argv.append(
                    "--canary" if c_suites == ("general",) else f"--canary={','.join(c_suites)}"
                )
        if safety_canary:
            argv.append("--safety-canary")
        if preserve_safety:
            argv.append("--preserve-safety")
        if gpus != 1:
            argv += ["--gpus", str(gpus)]
        if fsdp_offload:
            argv.append("--fsdp-offload")
        if verbose:
            argv.append("--verbose")

        parsed = cli_main.build_parser().parse_args(argv)
        if dry_run:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli_main._cmd_run(parsed)
            out_path = Path(out) if out is not None else Path("runs/dry-run")
            return RunResult(
                out_dir=out_path,
                exit_code=code,
                verdict=Verdict(status="dry_run", summary="Read-only dry run; nothing was trained."),
                recipe=buf.getvalue(),
            )

        code = cli_main._cmd_run(parsed)
        out_path = Path(getattr(parsed, "claimed", None) or out or "runs")
        receipt = _read_receipt_safe(out_path)
        recipe_text = recipe_path.read_text(encoding="utf-8") if recipe_path.is_file() else None
        return RunResult(
            out_dir=out_path,
            exit_code=code,
            verdict=Verdict.from_receipt(receipt),
            artifact=_find_artifact(out_path, receipt),
            recipe=recipe_text,
            receipt=receipt,
        )
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


def evaluate(
    model: str | Path,
    data: str | Path | None = None,
    *,
    against: str | Path | None = None,
    evals: Sequence[str] | str | None = None,
    out: str | Path | None = None,
    strict_gate: bool = False,
    redteam: bool = False,
    redteam_pack: str | Path | None = None,
    attacker: str | None = None,
    judge: str | None = None,
    device: str | None = None,
    dtype: str | None = None,
    batch_size: int | None = None,
) -> Verdict | dict[str, Any]:
    """Evaluate a saved model, or judge it ``against`` a reference model for a paired Verdict."""
    from actuator.eval.judge import judge_model, measure_model

    if evals is None:
        if redteam or redteam_pack is not None:
            eval_list: list[str] = []
        else:
            eval_list = ["heldout"] if data is not None else ["format-invariants"]
    elif isinstance(evals, str):
        eval_list = [tok.strip() for tok in evals.split(",") if tok.strip()]
    else:
        eval_list = [tok.strip() for item in evals for tok in str(item).split(",") if tok.strip()]

    wants_paired_v3 = (
        bool(redteam)
        or redteam_pack is not None
        or "safety" in eval_list
        or "epistemic" in eval_list
    )
    if wants_paired_v3:
        from actuator.eval import cli as eval_cli

        target_out = Path(out) if out is not None else Path(tempfile.mkdtemp(prefix="actuator-eval-"))
        ns = argparse.Namespace(
            artifact=str(model),
            evals=eval_list,
            data=str(data) if data is not None else None,
            against=str(against) if against is not None else None,
            out=str(target_out),
            tokenizer=None,
            device=device,
            dtype=dtype,
            max_new_tokens=24,
            chat_template=False,
            batch_size=batch_size,
            strict_gate=strict_gate,
            redteam=bool(redteam),
            redteam_pack=str(redteam_pack) if redteam_pack is not None else None,
            attacker=attacker,
            judge=judge,
            json=False,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            eval_cli.run(ns)
        receipt = _read_receipt_safe(target_out)
        return Verdict.from_receipt(receipt)

    data_str = str(data) if data is not None else None
    if against is not None:
        target_out = Path(out) if out is not None else Path(tempfile.mkdtemp(prefix="actuator-eval-"))
        result_dir = judge_model(
            str(model),
            str(against),
            evals=eval_list,
            data=data_str,
            out=str(target_out),
            strict_gate=strict_gate,
        )
        receipt = _read_receipt_safe(Path(result_dir))
        return Verdict.from_receipt(receipt)

    return measure_model(
        str(model),
        evals=eval_list,
        data=data_str,
        device=device,
        dtype=dtype,
        batch_size=batch_size,
    )


def export(
    artifact: str | Path,
    *,
    out: str | Path,
    gguf: bool | str | None = None,
    quant: str | None = None,
    imatrix: bool = False,
    ollama: str | None = None,
    ollama_replace: bool = False,
    merged: bool = False,
    torchao: str | bool | None = None,
    vllm: str | None = None,
    mlx: bool = False,
    q_bits: int | None = None,
    adapter: bool = False,
    no_judge: bool = False,
    export_anyway: bool = False,
    converter: str | None = None,
    target_vram: str | int | None = None,
    max_kld: float | None = None,
    alloc_mode: str = "imatrix",
    allocation: str | Path | None = None,
    context: int | None = None,
    kv_quant: str | int | None = None,
    cpu_moe: str | int | None = None,
    calibration_mode: str = "full",
    calibration_data: str | Path | None = None,
    calibration_mix: float = 0.3,
    eval_data: str | Path | None = None,
    prune_experts: int | None = None,
    trim_vocab: str | int | None = None,
    allow_unverified: bool = False,
    allow_custom_runtime: bool = False,
    no_nextn: bool = False,
    mtp: bool = False,
    pre_transform: str = "none",
    algorithm: str = "rtn",
    block_size: int | None = None,
    mlx_method: str = "convert",
    q_mode: str = "affine",
    q_group_size: int | None = None,
    quant_predicate: str | None = None,
    target_bpw: float | None = None,
    dwq_cache_targets: bool | None = None,
    verbose: bool = False,
) -> ExportResult:
    """Export a trained model directory (or Hub ID) to GGUF/Ollama, merged 16-bit, vLLM, MLX, torchao, or LoRA adapter."""
    from actuator.cli import artifact as artifact_cli

    gguf_enabled = bool(gguf)
    effective_quant = quant
    if isinstance(gguf, str) and gguf.strip() and effective_quant is None:
        effective_quant = gguf.strip()

    torchao_arg: str | None = None
    if torchao is True:
        torchao_arg = ""
    elif isinstance(torchao, str):
        torchao_arg = torchao

    fmt = (
        "gguf"
        if gguf_enabled
        else "merged"
        if merged
        else "torchao"
        if torchao_arg is not None
        else "vllm"
        if vllm
        else "mlx"
        if mlx
        else "adapter"
        if adapter
        else "gguf"
    )
    if not any((gguf_enabled, merged, torchao_arg is not None, bool(vllm), mlx, adapter)):
        gguf_enabled = True

    ns = argparse.Namespace(
        artifact=str(artifact),
        gguf=gguf_enabled,
        merged=merged,
        torchao=torchao_arg,
        vllm=vllm,
        mlx=mlx,
        adapter=adapter,
        quant=effective_quant,
        imatrix=imatrix,
        ollama=ollama,
        ollama_replace=ollama_replace,
        converter=converter,
        q_bits=q_bits,
        no_judge=no_judge,
        export_anyway=export_anyway,
        target_vram=str(target_vram) if target_vram is not None else None,
        max_kld=max_kld,
        alloc_mode=alloc_mode,
        allocation=str(allocation) if allocation is not None else None,
        context=context,
        kv_quant=str(kv_quant) if kv_quant is not None else None,
        cpu_moe=str(cpu_moe) if cpu_moe is not None else None,
        calibration_mode=calibration_mode,
        calibration_data=str(calibration_data) if calibration_data is not None else None,
        calibration_mix=calibration_mix,
        eval_data=str(eval_data) if eval_data is not None else None,
        prune_experts=prune_experts,
        trim_vocab=str(trim_vocab) if trim_vocab is not None else None,
        allow_unverified=allow_unverified,
        allow_custom_runtime=allow_custom_runtime,
        no_nextn=no_nextn,
        mtp=mtp,
        pre_transform=pre_transform,
        algorithm=algorithm,
        block_size=block_size,
        mlx_method=mlx_method,
        q_mode=q_mode,
        q_group_size=q_group_size,
        quant_predicate=quant_predicate,
        target_bpw=target_bpw,
        dwq_cache_targets=dwq_cache_targets,
        out=str(out),
        verbose=verbose,
    )
    code = artifact_cli.export(ns)
    out_path = Path(out)
    files = (
        tuple(sorted(str(p.relative_to(out_path)) for p in out_path.rglob("*") if p.is_file()))
        if out_path.is_dir()
        else ()
    )
    return ExportResult(path=out_path, format=fmt, files=files, exit_code=code)


def compress_rotate(
    model: str | Path,
    *,
    out: str | Path,
    rotations: Sequence[str] | str = ("r1", "r2"),
    block_size: int | None = None,
    export_anyway: bool = False,
) -> ExportResult:
    """Apply offline SpinQuant weight rotation (``r1``/``r2``) and emit a 16-bit HF checkpoint."""
    from actuator.cli import compress as compress_cli

    rot_str = rotations if isinstance(rotations, str) else ",".join(rotations)
    ns = argparse.Namespace(
        compress_command="rotate",
        model=str(model),
        out=str(out),
        rotations=rot_str,
        block_size=block_size,
        export_anyway=export_anyway,
    )
    code = compress_cli.run(ns)
    out_path = Path(out)
    files = (
        tuple(sorted(str(p.relative_to(out_path)) for p in out_path.rglob("*") if p.is_file()))
        if out_path.is_dir()
        else ()
    )
    return ExportResult(path=out_path, format="rotated-16bit", files=files, exit_code=code)


def compress_prune(
    model: str | Path,
    *,
    out: str | Path,
    method: str = "reap",
    keep_ratio: float = 0.75,
    calibration_data: str | Path | None = None,
    calibration_mode: str = "full",
    calibration_mix: float = 0.3,
    export_anyway: bool = False,
) -> ExportResult:
    """Apply structural MoE expert pruning (REAP) and emit a smaller 16-bit HF MoE checkpoint."""
    from actuator.cli import compress as compress_cli

    ns = argparse.Namespace(
        compress_command="prune",
        model=str(model),
        out=str(out),
        method=method,
        keep_ratio=keep_ratio,
        calibration_data=str(calibration_data) if calibration_data is not None else None,
        calibration_mode=calibration_mode,
        calibration_mix=calibration_mix,
        export_anyway=export_anyway,
    )
    code = compress_cli.run(ns)
    out_path = Path(out)
    files = (
        tuple(sorted(str(p.relative_to(out_path)) for p in out_path.rglob("*") if p.is_file()))
        if out_path.is_dir()
        else ()
    )
    return ExportResult(path=out_path, format=f"pruned-{method}", files=files, exit_code=code)


def compress_recover(
    quantized: str | Path,
    *,
    against: str | Path,
    out: str | Path,
    method: str = "eora",
    rank: int = 64,
    tikhonov: float = 1e-4,
    calibration_data: str | Path | None = None,
    max_samples: int = 64,
    max_seq_len: int = 1024,
    export_anyway: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build a training-free EoRA recovery LoRA adapter for a dense ``compressed-tensors`` model."""
    from actuator.compress.eora import recover_eora

    return recover_eora(
        quantized,
        against=against,
        out=out,
        method=method,
        rank=rank,
        tikhonov=tikhonov,
        calibration_data=calibration_data,
        max_samples=max_samples,
        max_seq_len=max_seq_len,
        export_anyway=export_anyway,
        dry_run=dry_run,
    )


def compress_draft_head(
    target_model: str | Path,
    *,
    out: str | Path,
    data: str | Path | None = None,
    method: str = "eagle3",
    steps: int | None = None,
    epochs: int | None = None,
    gguf_out: str | Path | None = None,
    draft_arch: str | None = None,
    sglang_url: str | None = None,
    mooncake_url: str | None = None,
    mooncake_master: str | None = None,
    export_anyway: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Train and export a speculative draft head (EAGLE-3 or MTP) via isolated SpecForge."""
    from actuator.compress.draft_head import train_draft_head

    return train_draft_head(
        target_model,
        data=data,
        out=out,
        method=method,
        steps=steps,
        epochs=epochs,
        gguf_out=gguf_out,
        draft_arch=draft_arch,
        sglang_url=sglang_url,
        mooncake_url=mooncake_url,
        mooncake_master=mooncake_master,
        export_anyway=export_anyway,
        dry_run=dry_run,
    )


def compress_search(
    model: str | Path,
    *,
    target_vram: str | int,
    out: str | Path,
    context: int = 32768,
    data: str | Path | None = None,
    eval_data: str | Path | None = None,
    trials: int = 8,
    max_kld: float | None = None,
    seed: int = 42,
    export_anyway: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run an Optuna multi-objective Pareto search over dynamic GGUF + KV + CPU-MoE configs."""
    from actuator.compress.quant_search import search_quant_config

    return search_quant_config(
        model,
        target_vram=target_vram,
        out=out,
        context=context,
        data=data,
        eval_data=eval_data,
        trials=trials,
        max_kld=max_kld,
        seed=seed,
        export_anyway=export_anyway,
        dry_run=dry_run,
    )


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
) -> dict[str, Any]:
    """Validate and execute a strictly linear ``PipelineRecipe`` (path, catalog ID, or mapping)."""
    from actuator.recipes import sequence

    resolved_recipe: Any = recipe
    if isinstance(recipe, (str, Path)):
        candidate = Path(str(recipe))
        if not candidate.is_file():
            from actuator.recipes.catalog import fetch_catalog

            resolved_recipe = fetch_catalog(str(recipe))

    return sequence.run_pipeline_recipe(
        resolved_recipe,
        out=out,
        model_override=str(model) if model is not None else None,
        calibration_override=str(calibration_data) if calibration_data is not None else None,
        eval_override=str(eval_data) if eval_data is not None else None,
        export_anyway=export_anyway,
        dry_run=dry_run,
        resume=resume,
        allow_hub=(not dry_run) if allow_hub is None else allow_hub,
    )


def merge(
    config: str | Path,
    *,
    out: str | Path,
    data: str | Path | None = None,
) -> RunResult:
    """Merge checkpoints using a mergekit YAML config and judge against every parent."""
    from actuator.doors import merge_cli

    ns = argparse.Namespace(
        config=str(config),
        out=str(out),
        data=str(data) if data is not None else None,
    )
    code = merge_cli.run(ns)
    out_path = Path(out)
    receipt = _read_receipt_safe(out_path / "against-1") or _read_receipt_safe(out_path)
    return RunResult(
        out_dir=out_path,
        exit_code=code,
        verdict=Verdict.from_receipt(receipt),
        artifact=_find_artifact(out_path),
        receipt=receipt,
    )


def abliterate(
    model: str | Path,
    *,
    out: str | Path,
    engine: str = "actuator",
    mode: str = "refusal",
    output: str | None = None,
    trials: int | None = None,
    rank: int = 1,
    biproject: bool = True,
    norm_preserve: bool = True,
    heal: bool = False,
    heal_steps: int = 30,
    data: str | Path | None = None,
    topic_pos: str | Path | None = None,
    topic_neg: str | Path | None = None,
    protect: str | Path | None = None,
    eval_topic: str | Path | None = None,
    topic_scorer: str | None = None,
    strict_gate: bool = False,
    gate_behavior: bool = False,
) -> RunResult:
    """Remove refusals, calibrate over-refusals, or abliterate a user-defined topic and compute its paired Verdict."""
    from actuator.doors import abliterate_cli

    ns = argparse.Namespace(
        model=str(model),
        out=str(out),
        engine=engine,
        mode=mode,
        output=output,
        trials=trials,
        rank=rank,
        no_biproject=not biproject,
        no_norm_preserve=not norm_preserve,
        heal=heal,
        heal_steps=heal_steps,
        data=str(data) if data is not None else None,
        topic_pos=str(topic_pos) if topic_pos is not None else None,
        topic_neg=str(topic_neg) if topic_neg is not None else None,
        protect=str(protect) if protect is not None else None,
        eval_topic=str(eval_topic) if eval_topic is not None else None,
        topic_scorer=topic_scorer,
        strict_gate=strict_gate,
        gate_behavior=gate_behavior,
    )
    code = abliterate_cli.run(ns)
    out_path = Path(out)
    receipt = _read_receipt_safe(out_path / "against-1") or _read_receipt_safe(out_path)
    return RunResult(
        out_dir=out_path,
        exit_code=code,
        verdict=Verdict.from_receipt(receipt),
        artifact=_find_artifact(out_path),
        receipt=receipt,
    )


def steer(
    model: str | Path,
    *,
    out: str | Path,
    preset: str | None = None,
    pos: str | Path | None = None,
    neg: str | Path | None = None,
    strength: float = 1.0,
    layers: str | Sequence[int] = "auto",
    bake: str | None = None,
    data: str | Path | None = None,
) -> dict[str, Any]:
    """Extract portable activation-steering vectors and optionally bake into an adapter or model."""
    from actuator.surgery.run import run_steer

    return run_steer(
        model,
        out,
        preset=preset,
        pos=pos,
        neg=neg,
        strength=strength,
        layers=layers,
        bake=bake,
        data=data,
    )


def diff(
    artifact: str | Path,
    *,
    against: str | Path | None = None,
    data: str | Path | None = None,
    concepts: str | Path | None = None,
    max_examples: int = 16,
    out: str | Path | None = None,
) -> dict[str, Any]:
    """Run behavioral and mechanistic model diffing and return the verified ``actuator.diff/v1`` report."""
    from actuator.diff.run import run_diff

    return run_diff(
        artifact,
        against=against,
        data=data,
        concepts=concepts,
        max_examples=max_examples,
        out=out,
    )


def compress_gguf(
    model: str | Path,
    *,
    out: str | Path,
    prune_experts: int | None = None,
    slice_mlp: str | int | Mapping[Any, Any] | None = None,
    trim_vocab: str | int | None = None,
    data: str | Path | None = None,
    imatrix: str | Path | None = None,
    max_kld: float | None = None,
    judge_data: str | Path | None = None,
    allow_unverified: bool = False,
    allow_custom_runtime: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run pure-GGUF modular structural compression (MoE pruning, MLP slicing, vocab trim)."""
    from actuator.cli import compress as compress_cli

    ns = argparse.Namespace(
        model=str(model),
        out=str(out),
        prune_experts=prune_experts,
        slice_mlp=slice_mlp,
        trim_vocab=trim_vocab,
        data=str(data) if data is not None else None,
        imatrix=str(imatrix) if imatrix is not None else None,
        max_kld=max_kld,
        judge_data=str(judge_data) if judge_data is not None else None,
        allow_unverified=allow_unverified,
        allow_custom_runtime=allow_custom_runtime,
        dry_run=dry_run,
        as_json=False,
    )
    return compress_cli.execute_compress(ns)


_compress_sdk = compress_gguf
compress = compress_gguf


def _resolve_compat_block_name(name: str, compat: Any) -> str | None:
    """Resolve a canonical block name registered in ``compat.BLOCKS``."""
    cleaned = name.strip()
    if cleaned in compat.BLOCKS:
        return cleaned
    low = cleaned.lower()
    if low in compat.BLOCKS:
        return low
    dashed = low.replace("_", "-")
    if dashed in compat.BLOCKS:
        return dashed
    underscored = low.replace("-", "_")
    if underscored in compat.BLOCKS:
        return underscored
    return None


def _traits_from_model_arg(model_arg: Any, *, allow_hub: bool, compat: Any) -> dict[str, Any]:
    """Convert a model path/ID to the lightweight ``model_traits`` dict used by transform chains."""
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


_CHAIN_KWARGS = frozenset({"model_traits", "host_kind", "allow_custom_runtime", "context"})


def check_compatibility(
    target: Any = None,
    **kwargs: Any,
) -> Any:
    """Validate a transform chain, block name, catalog/file recipe, pipeline, or export request."""
    from actuator.errors import ActuatorRefusal
    from actuator.recipes import compat, sequence

    if target is None and "format" in kwargs:
        fn = getattr(compat, "validate_export_compatibility", None)
        if fn is not None:
            call_kw = dict(kwargs)
            call_kw.pop("allow_hub", None)
            return fn(**call_kw)
        raise TypeError("validate_export_compatibility is unavailable on this compat module.")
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
        raw_str = str(target)
        candidate = Path(raw_str).expanduser()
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
                        default_kind = (
                            "hf-16bit"
                            if "hf-16bit" in contract.accepts
                            else sorted(contract.accepts)[0]
                        )
                        traits = compat.ModelTraits(
                            source="<unspecified>", artifact_kind=default_kind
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
                f"Recipe file not found: {raw_str!r}. Pass a registered block name, "
                "an existing YAML/TOML recipe path, or a catalog recipe ID."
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
            raise ActuatorRefusal(
                f"Recipe file {recipe_path} did not parse to a YAML/TOML mapping."
            )
        if sequence.is_pipeline_document(doc):
            return compat.validate_sequence(sequence.load_pipeline_recipe(doc), **kwargs)
        call_kw = dict(kwargs)
        call_kw.pop("allow_hub", None)
        return compat.validate_recipe_compatibility(doc, **call_kw)

    if target is not None:
        if isinstance(target, sequence.PipelineRecipe) or (
            isinstance(target, Mapping) and sequence.is_pipeline_document(target)
        ):
            return compat.validate_sequence(sequence.load_pipeline_recipe(target), **kwargs)
        fn = getattr(compat, "validate_recipe_compatibility", None)
        if fn is not None:
            call_kw = dict(kwargs)
            call_kw.pop("allow_hub", None)
            return fn(target, **call_kw)
    raise TypeError(
        "check_compatibility expects a sequence of block names, a block name, a recipe/pipeline "
        "path/catalog ID/dict, or format=... kwargs."
    )


def __getattr__(name: str) -> Any:
    """Lazy top-level exports so ``import actuator`` stays fast and zero-torch."""
    if name == "ControlConfig":
        from actuator.control import ControlConfig

        return ControlConfig
    if name == "attach_control":
        from actuator.control import attach_control

        return attach_control
    if name in ("LongContextClient", "LongContextConfig"):
        from actuator.adapters.inference import long_context

        return getattr(long_context, name)
    if name in ("patch_chunked_moe_mlp", "unpatch_chunked_moe_mlp"):
        from actuator.adapters.trl.fastpath import moe

        return getattr(moe, name)
    if name == "detect_local_clis":
        from actuator.eval.providers import detect_local_clis

        return detect_local_clis
    if name == "eval":
        return evaluate
    if name == "__version__":
        return version() or "unknown"
    raise AttributeError(f"module 'actuator' has no attribute {name!r}")
