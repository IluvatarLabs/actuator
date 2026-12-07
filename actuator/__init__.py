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
    "OpenDBSAConfig",
    "RunResult",
    "Verdict",
    "__version__",
    "abliterate",
    "attach_control",
    "disable_open_dbsa",
    "enable_open_dbsa",
    "eval",
    "evaluate",
    "export",
    "merge",
    "multidoc_reward_fn",
    "patch_chunked_moe_mlp",
    "patch_qwen4_qsa_fastpath",
    "run",
    "score_multidoc_response",
    "train",
    "unpatch_chunked_moe_mlp",
    "unpatch_qwen4_qsa_fastpath",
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

    if any(x is not None for x in (preserve_kl, replay_mix, adaptive_kl)):
        from actuator.cli._main import parse_control_flags

        cli_ctrl = parse_control_flags(
            argparse.Namespace(
                preserve_kl=preserve_kl,
                replay_mix=str(replay_mix) if replay_mix is not None else None,
                adaptive_kl=adaptive_kl,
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
    data: str | Path | Sequence[str | Path],
    *,
    model: str | None = None,
    method: str | None = None,
    engine: str | None = None,  # None: the engine `actuator train` picks for this computer
    preset: str = "balanced",
    eval_mode: str = "fast",
    strict_gate: bool = False,
    export_mode: str = "adapter",
    canary: bool = False,
    judge: str | None = None,
    control: Any = None,
    preserve_kl: float | None = None,
    replay_mix: str | float | None = None,
    adaptive_kl: float | None = None,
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
    verbose: bool = False,
    **overrides: Any,
) -> RunResult:
    """Fine-tune a model on ``data`` and return a :class:`RunResult` with its Before/After Verdict.

    Invokes the exact same recipe compilation and single-process training pipeline as
    ``actuator train``. Set ``dry_run=True`` for a strictly read-only preview with zero
    disk writes.
    """
    from actuator.cli import _main as cli_main

    sources = [str(data)] if isinstance(data, (str, Path)) else [str(d) for d in data]
    resolved_eval, resolved_judge = _split_eval_mode_and_judge(eval_mode, judge)
    resolved_control = _normalize_control(
        control,
        preserve_kl=preserve_kl,
        replay_mix=replay_mix,
        adaptive_kl=adaptive_kl,
    )

    argv: list[str] = ["train", *sources]
    if model is not None:
        argv += ["--model", str(model)]
    if method is not None:
        argv += ["--goal", str(method)]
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
    if export_mode:
        argv += ["--export", str(export_mode)]
    if canary:
        argv.append("--canary")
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
    if early_stop:
        argv.append("--early-stop")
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
    canary: bool | None = None,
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
            target_out = Path(out) if out is not None else Path(getattr(recipe, "report", "runs/run"))
            res = runner(
                recipe,
                out_dir=target_out,
                overwrite=overwrite,
                dry_run=dry_run,
                eval_mode=resolved_eval,
                strict_gate=strict_gate,
                export_mode=export_mode,
                canary=canary,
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
            argv.append("--canary")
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
    device: str | None = None,
    dtype: str | None = None,
    batch_size: int | None = None,
) -> Verdict | dict[str, Any]:
    """Evaluate a saved model, or judge it ``against`` a reference model for a paired Verdict."""
    from actuator.eval.judge import judge_model, measure_model

    if evals is None:
        eval_list = ["heldout"] if data is not None else ["format-invariants"]
    elif isinstance(evals, str):
        eval_list = [evals]
    else:
        eval_list = list(evals)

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
    verbose: bool = False,
) -> ExportResult:
    """Export a trained model directory to GGUF/Ollama, merged 16-bit, vLLM, MLX, torchao, or LoRA adapter."""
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
    data: str | Path | None = None,
) -> RunResult:
    """Remove over-refusals from ``model`` via heretic and compute its paired Verdict."""
    from actuator.doors import abliterate_cli

    ns = argparse.Namespace(
        model=str(model),
        out=str(out),
        data=str(data) if data is not None else None,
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
    if name in ("OpenDBSAConfig", "enable_open_dbsa", "disable_open_dbsa"):
        from actuator.adapters.trl.fastpath import sparse_attn

        return getattr(sparse_attn, name)
    if name in ("patch_qwen4_qsa_fastpath", "unpatch_qwen4_qsa_fastpath"):
        from actuator.adapters.trl.fastpath import qwen4_qsa

        return getattr(qwen4_qsa, name)
    if name in ("patch_chunked_moe_mlp", "unpatch_chunked_moe_mlp"):
        from actuator.adapters.trl.fastpath import moe

        return getattr(moe, name)
    if name in ("score_multidoc_response", "multidoc_reward_fn"):
        from actuator.probes.verifiers import multidoc

        return getattr(multidoc, name)
    if name == "eval":
        return evaluate
    if name == "__version__":
        return version() or "unknown"
    raise AttributeError(f"module 'actuator' has no attribute {name!r}")
