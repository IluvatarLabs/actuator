"""Actuator: fine-tune a language model on your own data and find out whether it got better.

All heavy dependencies (PyTorch, Transformers, TRL, PEFT, datasets) stay lazily imported
so ``import actuator`` is fast and zero-torch.
"""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "CompressedKVCache",
    "ContractMismatch",
    "ControlConfig",
    "ExportResult",
    "GracefulRewardWrapper",
    "IntegrityError",
    "RunResult",
    "Verdict",
    "__version__",
    "abliterate",
    "adapt_vocab",
    "attach_control",
    "build_antidoom_pairs",
    "check_compatibility",
    "company_brain_consolidate",
    "company_brain_ingest",
    "company_brain_query",
    "company_brain_revoke",
    "compose_soft_prompts",
    "compress",
    "compress_gguf",
    "compress_prune",
    "compress_recover",
    "compress_rotate",
    "convert",
    "decision",
    "detect_doom_loop",
    "detect_local_clis",
    "diff",
    "eval",
    "evaluate",
    "export",
    "export_kernel_kit",
    "group_judge_reward",
    "load_cartridge",
    "load_cartridge_prefix",
    "load_traces",
    "merge",
    "open_reward_head",
    "parse_pipeline_recipe",
    "patch_chunked_moe_mlp",
    "plan_recipe",
    "repair_traces",
    "router",
    "run",
    "run_pipeline",
    "run_skillopt_sleep",
    "steer",
    "synthesize_tasks",
    "train",
    "unpatch_chunked_moe_mlp",
    "verify_mlx_kernel",
    "verify_synthesized_task",
]

DISTRIBUTION = "actuator-train"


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
class Verdict:
    """Structured Before/After Verdict for a trained or evaluated model."""

    status: str
    certified: bool = False
    blocks_export: bool = False
    summary: str = ""
    samples: tuple[dict[str, Any], ...] = ()
    checks: tuple[dict[str, Any], ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_receipt(cls, receipt: Mapping[str, Any] | None) -> Verdict:
        if not receipt:
            return cls(status="not_evaluated", summary="No evaluation receipt recorded.")
        gate = dict(receipt.get("ship_gate") or {})
        checks = tuple(dict(c) for c in (gate.get("checks") or ()))
        heldout = dict(receipt.get("heldout") or {})
        samples = tuple(dict(s) for s in (heldout.get("examples") or ()) if isinstance(s, Mapping))
        return cls(
            status=str(gate.get("verdict") or _derive_verdict_status(gate, checks)),
            certified=bool(gate.get("certified", False)),
            blocks_export=bool(gate.get("blocks_export", False)),
            summary=str(gate.get("reason") or ""),
            samples=samples,
            checks=checks,
            raw=dict(gate),
        )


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
        kv_cache: str | None = None,
    ) -> str | dict[str, Any]:
        from actuator.cli.commands._sdk_helpers import chat_with_run

        return chat_with_run(
            self,
            prompt,
            compare=compare,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
            kv_cache=kv_cache,
        )

    def export(self, *, out: str | Path, **options: Any) -> ExportResult:
        """Export this run's trained model, bundle, or harness patch."""
        from actuator.cli.commands._sdk_helpers import find_artifact

        artifact = self.artifact or find_artifact(self.out_dir, self.receipt)
        if artifact is None:
            from actuator.errors import ActuatorRefusal

            raise ActuatorRefusal(f"No exportable model directory found under {self.out_dir}.")
        return export(artifact, out=out, **options)


def version() -> str | None:
    """Return the installed ``actuator-train`` distribution version, or checkout pyproject version."""
    import importlib.metadata

    try:
        return importlib.metadata.version(DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        pass
    import tomllib

    try:
        project = (
            tomllib.loads(
                (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(
                    encoding="utf-8"
                )
            ).get("project")
            or {}
        )
    except (OSError, ValueError):
        return None
    found = project.get("version") if project.get("name") == DISTRIBUTION else None
    return found if isinstance(found, str) else None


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
    """Fine-tune a model on ``data`` and return a :class:`RunResult` with its Verdict."""
    from actuator.cli.commands._sdk_helpers import train_sdk

    return train_sdk(
        data,
        {
            "model": model,
            "preset": preset,
            "eval_mode": eval_mode,
            "export_mode": export_mode,
            "out": out,
            "overwrite": overwrite,
            "dry_run": dry_run,
            **options,
        },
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
    verbose: bool = False,
    **overrides: Any,
) -> RunResult:
    """Execute a YAML recipe path, catalog ID, dict, or ``ApplianceRecipe`` end-to-end."""
    from actuator.cli.commands._sdk_helpers import run_sdk

    return run_sdk(
        recipe,
        {
            "out": out,
            "overwrite": overwrite,
            "dry_run": dry_run,
            "eval_mode": eval_mode,
            "strict_gate": strict_gate,
            "export_mode": export_mode,
            "verbose": verbose,
            **overrides,
        },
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
    """Evaluate a saved model, or judge it ``against`` a reference model for a paired Verdict."""
    from actuator.cli.commands._sdk_helpers import evaluate_sdk

    return evaluate_sdk(
        model,
        data,
        against=against,
        evals=evals,
        out=out,
        strict_gate=strict_gate,
        harness=harness,
        options=options,
    )


def export(artifact: str | Path, *, out: str | Path, **options: Any) -> ExportResult:
    """Export a trained model directory or Hub ID to GGUF/Ollama, merged 16-bit, vLLM, MLX, torchao, LoRA adapter, bundle, or harness patch."""
    from actuator.cli.commands._sdk_helpers import export_sdk

    return export_sdk(artifact, out, options)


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
    from actuator.cli.commands._sdk_helpers import list_output_files

    rot_str = rotations if isinstance(rotations, str) else ",".join(rotations)
    code = compress_cli.run(
        argparse.Namespace(
            compress_command="rotate",
            model=str(model),
            out=str(out),
            rotations=rot_str,
            block_size=block_size,
            export_anyway=export_anyway,
        )
    )
    out_path = Path(out)
    return ExportResult(
        path=out_path, format="rotated-16bit", files=list_output_files(out_path), exit_code=code
    )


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
    from actuator.cli.commands._sdk_helpers import list_output_files

    code = compress_cli.run(
        argparse.Namespace(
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
    )
    out_path = Path(out)
    return ExportResult(
        path=out_path, format=f"pruned-{method}", files=list_output_files(out_path), exit_code=code
    )


def compress_recover(
    quantized: str | Path,
    *,
    against: str | Path,
    out: str | Path,
    method: str = "eora",
    rank: int = 64,
    **options: Any,
) -> dict[str, Any]:
    """Build a training-free EoRA recovery LoRA adapter for a dense ``compressed-tensors`` model."""
    from actuator.cli.commands._sdk_helpers import extract_options
    from actuator.compress.eora import recover_eora

    opts = extract_options(
        "compress_recover",
        {
            "tikhonov": 1e-4,
            "calibration_data": None,
            "max_samples": 64,
            "max_seq_len": 1024,
            "export_anyway": False,
            "dry_run": False,
        },
        options,
    )
    return recover_eora(quantized, against=against, out=out, method=method, rank=rank, **opts)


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
    """Validate and execute a unified ``steps:`` pipeline recipe."""
    from actuator.cli.commands._sdk_helpers import extract_options
    from actuator.recipes import pipeline as pipeline_mod
    from actuator.recipes import stages

    opts = extract_options("run_pipeline", {"overwrite": False, "verbose": False}, options)
    resolved: Any = recipe
    if isinstance(recipe, (str, Path)):
        candidate = Path(str(recipe))
        if not candidate.is_file():
            from actuator.recipes.catalog import fetch_catalog

            resolved = fetch_catalog(str(recipe))
        else:
            resolved = candidate
    loaded_pipe = stages.load_pipeline_document(resolved)
    if model is not None:
        loaded_pipe = loaded_pipe.model_copy(update={"model": str(model)})
    return pipeline_mod.run_steps_pipeline(
        loaded_pipe,
        out_dir=out,
        overwrite=opts["overwrite"],
        dry_run=dry_run,
        verbose=opts["verbose"],
        calibration_data=calibration_data,
        eval_data=eval_data,
        export_anyway=export_anyway,
        resume=resume,
        allow_hub=allow_hub,
    )


def convert(
    model: str | Path,
    *,
    out: str | Path,
    preset: str = "standard",
    dry_run: bool = False,
    **options: Any,
) -> dict[str, Any]:
    """Convert a dense transformer into a native ``Qwen3_5ForCausalLM`` hybrid (RADLADS)."""
    from actuator.cli.commands._sdk_helpers import convert_sdk

    return convert_sdk(model, out, preset, dry_run, options)


def merge(
    config: str | Path | None = None,
    *,
    out: str | Path,
    data: str | Path | None = None,
    mode: str | None = None,
    adapters: Sequence[str | Path] | None = None,
    weights: Sequence[float] | float | None = None,
    method: str = "cat",
    **options: Any,
) -> RunResult:
    """Merge checkpoints via mergekit YAML, or compose LoRA adapters (``lora_soup`` / ``super_adapter``)."""
    from actuator.cli.commands._sdk_helpers import merge_sdk

    return merge_sdk(
        config,
        out=out,
        data=data,
        mode=mode,
        adapters=adapters,
        weights=weights,
        method=method,
        options=options,
    )


def abliterate(
    model: str | Path,
    *,
    out: str | Path,
    engine: str = "actuator",
    method: str = "orthogonal",
    mode: str = "refusal",
    data: str | Path | None = None,
    strict_gate: bool = False,
    **options: Any,
) -> RunResult:
    """Remove refusals, calibrate over-refusals, or abliterate a user-defined topic with paired Verdict."""
    from actuator.cli.commands._sdk_helpers import abliterate_sdk

    return abliterate_sdk(
        model,
        out=out,
        engine=engine,
        method=method,
        mode=mode,
        data=data,
        strict_gate=strict_gate,
        options=options,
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
        artifact, against=against, data=data, concepts=concepts, max_examples=max_examples, out=out
    )


def compress_gguf(
    model: str | Path,
    *,
    out: str | Path,
    prune_experts: int | None = None,
    slice_mlp: str | int | Mapping[Any, Any] | None = None,
    trim_vocab: str | int | None = None,
    dry_run: bool = False,
    **options: Any,
) -> dict[str, Any]:
    """Run pure-GGUF modular structural compression (MoE pruning, MLP slicing, vocab trim)."""
    from actuator.cli.commands._sdk_helpers import compress_gguf_sdk

    return compress_gguf_sdk(
        model,
        out=out,
        prune_experts=prune_experts,
        slice_mlp=slice_mlp,
        trim_vocab=trim_vocab,
        dry_run=dry_run,
        options=options,
    )


# Kept for actuator.compress._CallableCompressModule when actuator.compress.* is imported.
_compress_sdk = compress_gguf
compress = compress_gguf


def check_compatibility(target: Any = None, **kwargs: Any) -> Any:
    """Validate a transform chain, block name, catalog/file recipe, pipeline, or export request."""
    from actuator.cli.commands._sdk_helpers import check_compatibility_sdk

    return check_compatibility_sdk(target, kwargs)


def __getattr__(name: str) -> Any:
    """Lazy top-level exports so ``import actuator`` stays fast and zero-torch."""
    if name == "eval":
        return evaluate
    if name == "__version__":
        return version() or "unknown"
    lazy_map: dict[str, tuple[str, str]] = {
        "ControlConfig": ("actuator.control", "ControlConfig"),
        "attach_control": ("actuator.control", "attach_control"),
        "CompressedKVCache": ("actuator.adapters.inference.kv_cache", "CompressedKVCache"),
        "patch_chunked_moe_mlp": ("actuator.adapters.trl.fastpath.moe", "patch_chunked_moe_mlp"),
        "unpatch_chunked_moe_mlp": (
            "actuator.adapters.trl.fastpath.moe",
            "unpatch_chunked_moe_mlp",
        ),
        "detect_local_clis": ("actuator.eval.providers", "detect_local_clis"),
        "parse_pipeline_recipe": ("actuator.recipes.stages", "parse_pipeline_recipe"),
        "load_traces": ("actuator.harness.traces", "load_traces"),
        "repair_traces": ("actuator.harness.trace_repair", "build_trace_repair_dataset"),
        "run_skillopt_sleep": ("actuator.harness.skillopt_sleep", "run_skillopt_sleep"),
        "group_judge_reward": ("actuator.probes.group_judge", "group_judge_reward"),
        "synthesize_tasks": ("actuator.harness.task_synth", "synthesize_tasks"),
        "verify_synthesized_task": ("actuator.harness.task_synth", "verify_synthesized_task"),
        "company_brain_consolidate": ("actuator.company_brain", "company_brain_consolidate"),
        "company_brain_ingest": ("actuator.company_brain", "company_brain_ingest"),
        "company_brain_query": ("actuator.company_brain", "company_brain_query"),
        "company_brain_revoke": ("actuator.company_brain", "company_brain_revoke"),
        "plan_recipe": ("actuator.recipes.plan", "plan_recipe"),
        "export_kernel_kit": ("actuator.actuators.export", "export_kernel_kit"),
        "adapt_vocab": ("actuator.compress.vocab_adapt", "adapt_tokenizer"),
        "load_cartridge": ("actuator.adapters.specialist.cartridge", "load_cartridge_prefix"),
        "load_cartridge_prefix": (
            "actuator.adapters.specialist.cartridge",
            "load_cartridge_prefix",
        ),
        "compose_soft_prompts": ("actuator.compress.soft_prompt", "compose_soft_prompts"),
        "open_reward_head": ("actuator.adapters.specialist.reward_head", "open_reward_head"),
        "verify_mlx_kernel": ("actuator.kernels.mlx_backend", "verify_mlx_kernel"),
        "detect_doom_loop": ("actuator.adapters.trl.antidoom", "detect_doom_loop"),
        "build_antidoom_pairs": ("actuator.adapters.trl.antidoom", "build_antidoom_pairs"),
        "GracefulRewardWrapper": ("actuator.probes.abstention", "GracefulRewardWrapper"),
        "decision": ("actuator.adapters.specialist.runtime", "open_decision"),
        "router": ("actuator.adapters.specialist.runtime", "open_router"),
        "ContractMismatch": ("actuator.adapters.specialist.runtime", "ContractMismatch"),
        "IntegrityError": ("actuator.adapters.specialist.runtime", "IntegrityError"),
    }
    target = lazy_map.get(name)
    if target is not None:
        return getattr(importlib.import_module(target[0]), target[1])
    raise AttributeError(f"module 'actuator' has no attribute {name!r}")
