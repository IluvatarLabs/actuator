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
    "AllotropeKVSlab",
    "CompressedKVCache",
    "ContractMismatch",
    "ControlConfig",
    "EpisodicChatSession",
    "EpisodicMemory",
    "ExportResult",
    "GracefulRewardWrapper",
    "IntegrityError",
    "LongContextClient",
    "LongContextConfig",
    "MemoryRecord",
    "RalJudgeController",
    "RunResult",
    "SoloSpecDecoder",
    "TrainerApiClient",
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
    "compress_draft_head",
    "compress_gguf",
    "compress_prune",
    "compress_recover",
    "compress_rotate",
    "compress_search",
    "convert",
    "decision",
    "detect_doom_loop",
    "detect_local_clis",
    "diff",
    "eval",
    "evaluate",
    "evaluate_multi_harness_generalization",
    "export",
    "export_kernel_kit",
    "export_tokenizer_kit",
    "fit_boost_weights",
    "group_judge_reward",
    "import_swarm_traces",
    "load_cartridge",
    "load_cartridge_prefix",
    "load_traces",
    "merge",
    "open_reward_head",
    "parse_pipeline_recipe",
    "patch_chunked_moe_mlp",
    "plan_recipe",
    "recover_lm_head_self_distill_torch",
    "repair_traces",
    "router",
    "run",
    "run_forge",
    "run_pipeline",
    "run_skillopt_sleep",
    "run_swarm_eval",
    "run_swarm_rollouts",
    "run_triaxis_coopt",
    "steer",
    "synthesize_tasks",
    "train",
    "unpatch_chunked_moe_mlp",
    "verify_mlx_kernel",
    "verify_synthesized_task",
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
        kv_cache: str | None = None,
    ) -> str | dict[str, Any]:
        """Generate a reply from this run's trained model (or compare against its base)."""
        if kv_cache is not None:
            from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

            kv_cache = normalize_kv_cache_mode(kv_cache)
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
                kv_cache=kv_cache,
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
        settings = {
            "temperature": eff_temp,
            "max_tokens": max_tokens,
            "thinking": thinking,
            "kv_cache": kv_cache,
        }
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
        bundle: bool = False,
        harness_patch: bool = False,
        acl_scope: str | None = None,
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
        """Export this run's trained model, bundle, or harness patch."""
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
            bundle=bundle,
            harness_patch=harness_patch,
            acl_scope=acl_scope,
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
        out_dir / "decision_bundle",
        out_dir / "router_bundle",
        out_dir / "bundle",
        out_dir / "harness_patch",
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
        or (result.get("final_artifact") if isinstance(result, Mapping) else None)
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
    gguf_file: str | None = None,
    gguf_packed: str | bool | None = None,
    offload_layers: str | int | None = None,
    engram_offload: str | None = None,
    vram_limit_gb: float | None = None,
    vllm_weight_sharing: str | bool | None = None,
    actgra_rank: int | None = None,
    actgra_remainder_bits: int | None = None,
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
    harness: str | None = None,
    coopt: str = "off",
    harness_opt: str | None = None,
    reflection_model: str | None = None,
    reflection_api_base: str | None = None,
    guard: bool = False,
    efficiency_shaping: bool = False,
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
    if gguf_file is not None:
        argv += ["--gguf-file", str(gguf_file)]
    if gguf_packed is not None:
        packed_val = (
            "true" if gguf_packed is True else ("false" if gguf_packed is False else str(gguf_packed))
        )
        argv += ["--gguf-packed", packed_val]
    if offload_layers is not None:
        offload_val = "none" if offload_layers is False else str(offload_layers)
        argv += ["--offload-layers", offload_val]
    if engram_offload is not None:
        engram_val = "none" if engram_offload is False else str(engram_offload)
        argv += ["--engram-offload", engram_val]
    if vram_limit_gb is not None:
        argv += ["--vram-limit-gb", str(vram_limit_gb)]
    if vllm_weight_sharing is not None:
        sharing_val = "none" if vllm_weight_sharing is False else str(vllm_weight_sharing)
        argv += ["--vllm-weight-sharing", sharing_val]
    if actgra_rank is not None:
        argv += ["--actgra-rank", str(actgra_rank)]
    if actgra_remainder_bits is not None:
        argv += ["--actgra-remainder-bits", str(actgra_remainder_bits)]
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
    if harness is not None:
        argv += ["--harness", str(harness)]
    if coopt and str(coopt).strip().lower() != "off":
        argv += ["--coopt", str(coopt)]
    if harness_opt is not None:
        argv += ["--harness-opt", str(harness_opt)]
    if reflection_model is not None:
        argv += ["--reflection-model", str(reflection_model)]
    if reflection_api_base is not None:
        argv += ["--reflection-api-base", str(reflection_api_base)]
    if guard:
        argv.append("--guard")
    if efficiency_shaping:
        argv.append("--efficiency-shaping")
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


def _deep_copy_mapping(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _deep_copy_mapping(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_copy_mapping(v) for v in obj]
    return obj


def _apply_recipe_overrides(
    document: Mapping[str, Any], overrides: Mapping[str, Any]
) -> dict[str, Any]:
    """Apply top-level and dotted overrides (e.g. ``training.learning_rate``) onto a recipe dict."""
    merged: dict[str, Any] = _deep_copy_mapping(document)
    for raw_key, val in overrides.items():
        parts = [p for p in str(raw_key).split(".") if p]
        if not parts:
            continue
        cursor: dict[str, Any] = merged
        for part in parts[:-1]:
            existing = cursor.get(part)
            if not isinstance(existing, dict):
                existing = {}
                cursor[part] = existing
            cursor = existing
        leaf = parts[-1]
        if isinstance(val, Mapping) and isinstance(cursor.get(leaf), dict):
            cursor[leaf] = _apply_recipe_overrides(cursor[leaf], val)
        else:
            cursor[leaf] = _deep_copy_mapping(val)
    # Budget length is mutually exclusive (steps vs. epochs): overriding one clears the other
    # unless the caller explicitly passed both (which schema validation should still refuse).
    if isinstance(merged.get("budget"), dict):
        override_keys = {str(k) for k in overrides}
        budget_override = overrides.get("budget")
        nested_keys = (
            set(budget_override.keys()) if isinstance(budget_override, Mapping) else set()
        )
        set_steps = "budget.steps" in override_keys or "steps" in nested_keys
        set_epochs = "budget.epochs" in override_keys or "epochs" in nested_keys
        if set_steps and not set_epochs:
            merged["budget"].pop("epochs", None)
        elif set_epochs and not set_steps:
            merged["budget"].pop("steps", None)
    return merged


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


def _dump_recipe_doc(obj: Any) -> dict[str, Any]:
    """Serialize a parsed recipe/pipeline object without auto-recorded ``source`` or unset
    defaults so re-parsing after applying overrides never trips ``source`` or toggle checks."""
    base_doc = obj.model_dump(
        mode="python", exclude={"source"}, exclude_none=True, exclude_unset=True
    )
    budget = base_doc.get("budget")
    if isinstance(budget, dict) and "epochs" in budget and "steps" in budget:
        budget.pop("steps", None)
    return base_doc


def _split_run_overrides(
    overrides: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Partition ``actuator.run(**overrides)`` into CLI flags vs. recipe document overrides."""
    cli_overrides: dict[str, Any] = {}
    doc_overrides: dict[str, Any] = {}
    for key, val in overrides.items():
        if key in _RUN_CLI_BOOL_FLAGS or key in _RUN_CLI_VALUE_FLAGS:
            if val is not None:
                cli_overrides[key] = val
        else:
            doc_overrides[key] = val
    return cli_overrides, doc_overrides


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
    reflection_model: str | None = None,
    reflection_api_base: str | None = None,
    gpus: int = 1,
    fsdp_offload: bool = False,
    verbose: bool = False,
    **overrides: Any,
) -> RunResult:
    """Execute a YAML recipe path, catalog ID, dict, or ``ApplianceRecipe`` end-to-end.

    ``reflection_model`` and ``reflection_api_base`` override the reflection LM for
    multi-step harness pipelines. Additional ``**overrides`` support both CLI execution
    flags (such as ``early_stop``, ``allow_high_lr``, ``preserve_kl``) and recipe document
    keys — including nested dotted paths like ``{"training.learning_rate": 5e-5}`` — across
    local YAML/TOML paths, catalog IDs, mappings, and recipe objects.
    """
    from actuator.cli import _main as cli_main
    from actuator.cli import launch

    resolved_eval, resolved_judge = (
        _split_eval_mode_and_judge(eval_mode, judge) if eval_mode is not None else (None, judge)
    )
    cli_overrides, doc_overrides = _split_run_overrides(overrides)

    # Direct in-process fast path when passed a recipe/pipeline object and single-GPU non-strict run
    if not isinstance(recipe, (str, Path, Mapping)):
        from types import SimpleNamespace

        from actuator.errors import ActuatorRefusal
        from actuator.recipes import sequence
        from actuator.recipes.stages import PipelineRecipe, parse_pipeline_recipe

        if isinstance(recipe, sequence.PipelineRecipe):
            unsupported_seq = [k for k in cli_overrides if k != "export_anyway"]
            if export_mode is not None:
                unsupported_seq.append("export_mode")
            if reflection_model is not None:
                unsupported_seq.append("reflection_model")
            if reflection_api_base is not None:
                unsupported_seq.append("reflection_api_base")
            if unsupported_seq:
                raise ActuatorRefusal(
                    f"actuator.run() cannot apply {', '.join(unsupported_seq)} to a linear "
                    "sequence PipelineRecipe (stages:). Remove those overrides or use a "
                    "training recipe."
                )
            active_seq = recipe
            if doc_overrides:
                merged_seq = _apply_recipe_overrides(_dump_recipe_doc(active_seq), doc_overrides)
                active_seq = sequence.load_pipeline_recipe(merged_seq)
                active_seq._source = recipe._source
                active_seq._source_sha256 = recipe._source_sha256
            target_out = Path(out) if out is not None else Path("runs") / (active_seq.name or "pipeline")
            res = sequence.run_pipeline_recipe(
                active_seq,
                out=target_out,
                export_anyway=bool(cli_overrides.get("export_anyway", False)),
                overwrite=overwrite,
                dry_run=dry_run,
                allow_hub=not dry_run,
            )
            if dry_run:
                return RunResult(
                    out_dir=target_out,
                    exit_code=0,
                    verdict=Verdict(status="dry_run", summary="Read-only dry run; nothing was trained."),
                    receipt=res if isinstance(res, dict) else None,
                )
            return _result_from_pipeline(res, out_dir=target_out)
        if isinstance(recipe, PipelineRecipe):
            from actuator.recipes.pipeline import run_pipeline_recipe

            unsupported_pipe = [k for k in cli_overrides if k != "new_run_id"]
            if unsupported_pipe:
                raise ActuatorRefusal(
                    f"actuator.run() cannot apply {', '.join(unsupported_pipe)} directly to a "
                    "multi-step PipelineRecipe (steps:). Set step-level options inside the "
                    "pipeline document or pass overrides via recipe fields."
                )
            active_pipe = recipe
            if doc_overrides:
                merged_pipe = _apply_recipe_overrides(_dump_recipe_doc(active_pipe), doc_overrides)
                active_pipe = parse_pipeline_recipe(merged_pipe, source=active_pipe.source)
            if reflection_model is not None or reflection_api_base is not None:
                active_pipe = cli_main._apply_pipeline_reflection_overrides(
                    active_pipe, reflection_model, reflection_api_base
                )
            target_out = Path(out) if out is not None else Path(active_pipe.report)
            res = run_pipeline_recipe(
                active_pipe,
                out_dir=target_out,
                overwrite=overwrite,
                dry_run=dry_run,
                verbose=verbose,
                new_run_id=cli_overrides.get("new_run_id"),
                reflection_model=reflection_model,
                reflection_api_base=reflection_api_base,
                strict_gate=bool(strict_gate) if strict_gate is not None else False,
                gpus=gpus,
                export_mode=export_mode,
            )
            return _result_from_pipeline(res, out_dir=target_out)
        runner = launch._pipeline_runner()
        can_run_inprocess = (
            runner is not None
            and gpus == 1
            and resolved_eval != "strict"
            and set(cli_overrides) <= _INPROCESS_SUPPORTED_CLI_KEYS
            and reflection_model is None
            and reflection_api_base is None
        )
        if can_run_inprocess:
            active_recipe = recipe
            effective_doc_overrides = dict(doc_overrides)
            if "gguf_file" in cli_overrides:
                effective_doc_overrides["gguf_file"] = str(cli_overrides["gguf_file"])
            if effective_doc_overrides:
                from actuator.recipes.schema import parse_recipe

                base_doc = _dump_recipe_doc(active_recipe)
                merged_doc = _apply_recipe_overrides(base_doc, effective_doc_overrides)
                active_recipe = parse_recipe(
                    merged_doc, source=getattr(active_recipe, "source", "<recipe>")
                )
            if cli_overrides.get("allow_high_lr"):
                from actuator.recipes.schema import PreFlightSection

                pf = getattr(active_recipe, "pre_flight", None)
                new_pf = (
                    pf.model_copy(update={"allow_high_lr": True})
                    if pf is not None
                    else PreFlightSection(allow_high_lr=True)
                )
                active_recipe = active_recipe.model_copy(update={"pre_flight": new_pf})
            if cli_overrides.get("early_stop"):
                from actuator.recipes.pipeline import early_stopped

                active_recipe = early_stopped(active_recipe)
            ctrl_args = SimpleNamespace(
                preserve_kl=cli_overrides.get("preserve_kl"),
                replay_mix=cli_overrides.get("replay_mix"),
                adaptive_kl=cli_overrides.get("adaptive_kl"),
                adaptive_kl_ema=cli_overrides.get("adaptive_kl_ema"),
                adaptive_kl_factor=cli_overrides.get("adaptive_kl_factor"),
                preserve_safety=bool(preserve_safety),
                safety_data=cli_overrides.get("safety_data"),
                agem=bool(cli_overrides.get("agem", False)),
            )
            ctrl_merged = cli_main.parse_control_flags(
                ctrl_args, base=getattr(active_recipe, "control", None)
            )
            if ctrl_merged is not None:
                active_recipe = active_recipe.model_copy(update={"control": ctrl_merged})
            if resolved_eval == "none" and (safety_canary or preserve_safety):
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
                use_cache=not bool(cli_overrides.get("no_cache", False)),
                new_run_id=cli_overrides.get("new_run_id"),
            )
            return _result_from_pipeline(res, out_dir=target_out)

    # Resolve path, catalog ID, mapping, or fallback recipe object to a YAML file for CLI execution
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        if isinstance(recipe, Mapping):
            temp_dir = tempfile.TemporaryDirectory(prefix="actuator-sdk-recipe-")
            recipe_path = Path(temp_dir.name) / "recipe.yaml"
            # JSON is valid YAML 1.2 (keeps actuator/__init__.py stdlib-only!)
            payload = _apply_recipe_overrides(recipe, doc_overrides) if doc_overrides else dict(recipe)
            recipe_path.write_text(
                json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
            )
        elif hasattr(recipe, "model_dump"):
            temp_dir = tempfile.TemporaryDirectory(prefix="actuator-sdk-recipe-")
            recipe_path = Path(temp_dir.name) / "recipe.yaml"
            base_doc = _dump_recipe_doc(recipe)
            payload = _apply_recipe_overrides(base_doc, doc_overrides) if doc_overrides else base_doc
            recipe_path.write_text(
                json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
            )
        else:
            candidate = Path(str(recipe))
            if candidate.is_file():
                if doc_overrides:
                    import yaml

                    from actuator.recipes.schema import _read_recipe_document

                    base_doc, _, _ = _read_recipe_document(candidate)
                    merged_doc = _apply_recipe_overrides(base_doc, doc_overrides)
                    temp_dir = tempfile.TemporaryDirectory(prefix="actuator-sdk-override-")
                    recipe_path = Path(temp_dir.name) / "recipe.yaml"
                    recipe_path.write_text(
                        yaml.safe_dump(merged_doc, sort_keys=False), encoding="utf-8"
                    )
                else:
                    recipe_path = candidate
            else:
                # Allow passing a catalog id like "sft/qwen3-4b-qlora"
                _, catalog_yaml = cli_main._fetch_catalog_text(str(recipe))
                temp_dir = tempfile.TemporaryDirectory(prefix="actuator-sdk-catalog-")
                recipe_path = Path(temp_dir.name) / "recipe.yaml"
                if doc_overrides:
                    import yaml

                    loaded_doc = yaml.safe_load(catalog_yaml)
                    if isinstance(loaded_doc, Mapping):
                        merged_doc = _apply_recipe_overrides(loaded_doc, doc_overrides)
                        recipe_path.write_text(
                            yaml.safe_dump(merged_doc, sort_keys=False), encoding="utf-8"
                        )
                    else:
                        recipe_path.write_text(catalog_yaml, encoding="utf-8")
                else:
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
        if reflection_model is not None:
            argv += ["--reflection-model", str(reflection_model)]
        if reflection_api_base is not None:
            argv += ["--reflection-api-base", str(reflection_api_base)]
        for cli_key, cli_val in cli_overrides.items():
            if cli_key in _RUN_CLI_BOOL_FLAGS:
                if cli_val:
                    argv.append(_RUN_CLI_BOOL_FLAGS[cli_key])
            elif cli_key in _RUN_CLI_VALUE_FLAGS:
                argv += [_RUN_CLI_VALUE_FLAGS[cli_key], str(cli_val)]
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
    harness: str | None = None,
    effort_frontier: str | bool | Mapping[str, Sequence[Any]] | None = "off",
    k_attempts: int = 3,
    base_rollouts: Sequence[Any] | None = None,
    candidate_rollouts: Sequence[Any] | None = None,
    effort_frontier_arms: Mapping[str, Sequence[Any]] | None = None,
    rollout_runner: Any = None,
    llm_url: str | None = None,
    harness_patch: str | Path | None = None,
    reasoning_effort: str | None = None,
) -> Verdict | dict[str, Any]:
    """Evaluate a saved model, or judge it ``against`` a reference model for a paired Verdict.

    With ``harness``, ``model`` is judged ``against`` its original inside that agent harness on
    the Harbor tasks ``data`` names (``harbor:<owner/repo>`` or a local task folder),
    ``k_attempts`` each, by ``actuator eval --harness``'s own path
    (:func:`actuator.eval.cli.judge_in_harness`): a run folder or bundle is judged as what it
    kept (its adapter loaded into the model server Actuator starts on an NVIDIA graphics card,
    or into the one ``llm_url`` names; its harness patch), ``effort_frontier`` is ``off`` or
    ``full``, and the verdict is written into ``out`` (a new or empty folder; a temporary one
    when none is given). Both models are judged at ``reasoning_effort`` (``off``, ``on``,
    ``low``, ``medium``, ``high`` or ``xhigh``), by default the setting the adapter was trained
    at when Actuator recorded it; the Verdict warns when the two differ. ``rollout_runner``
    replaces Actuator's rollout runner (no server is started and no adapter loaded for it).
    ``base_rollouts`` and ``candidate_rollouts`` (with ``effort_frontier_arms``) judge rollouts
    already made, and nothing is run.
    """
    if harness is not None:
        unread = [
            name
            for name, value in (
                ("evals", evals),
                ("device", device),
                ("dtype", dtype),
                ("batch_size", batch_size),
            )
            if value is not None
        ]
        if unread:
            from actuator.errors import ActuatorRefusal

            raise ActuatorRefusal(
                f"{', '.join(unread)} {'is' if len(unread) == 1 else 'are'} not read with "
                "harness=NAME: the tasks are data=harbor:<owner/repo> (or a local task folder), "
                "and the models are served to the harness. Leave "
                f"{'it' if len(unread) == 1 else 'them'} out. Nothing was judged."
            )
        return _evaluate_harness_sdk(
            model=model,
            data=data,
            against=against,
            out=out,
            strict_gate=strict_gate,
            harness=harness,
            effort_frontier=effort_frontier,
            k_attempts=k_attempts,
            base_rollouts=base_rollouts,
            candidate_rollouts=candidate_rollouts,
            effort_frontier_arms=effort_frontier_arms,
            rollout_runner=rollout_runner,
            llm_url=llm_url,
            harness_patch=harness_patch,
            reasoning_effort=reasoning_effort,
        )

    if reasoning_effort is not None:
        from actuator.errors import ActuatorRefusal

        raise ActuatorRefusal(
            "reasoning_effort goes with harness=NAME: it sets the reasoning setting harness "
            "rollouts are judged at. Leave it out, or pass harness=NAME. Nothing was judged."
        )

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


def _evaluate_harness_sdk(
    *,
    model: str | Path,
    data: str | Path | None,
    against: str | Path | None,
    out: str | Path | None,
    strict_gate: bool,
    harness: str,
    effort_frontier: str | bool | Mapping[str, Sequence[Any]] | None,
    k_attempts: int,
    base_rollouts: Sequence[Any] | None,
    candidate_rollouts: Sequence[Any] | None,
    effort_frontier_arms: Mapping[str, Sequence[Any]] | None,
    rollout_runner: Any,
    llm_url: str | None,
    harness_patch: str | Path | None,
    reasoning_effort: str | None = None,
) -> Verdict:
    from actuator.audit.shipgate import evaluate_harness_ship_gate
    from actuator.errors import ActuatorRefusal
    from actuator.eval.harness_verdict import evaluate_harness_verdict, read_trained_reasoning
    from actuator.harness.contracts import reasoning_control, reasoning_setting

    try:
        asked_effort = reasoning_control(reasoning_effort)
    except ValueError as exc:
        raise ActuatorRefusal(f"reasoning_effort: {exc}. Nothing was judged.") from None
    k = int(k_attempts)
    if k < 1:
        raise ActuatorRefusal(f"k_attempts must be 1 or more, got {k_attempts}. Nothing was judged.")
    out_dir = Path(out).expanduser() if out is not None else None
    if out_dir is not None and out_dir.exists() and (
        not out_dir.is_dir() or any(out_dir.iterdir())
    ):
        raise ActuatorRefusal(
            f"{out_dir} already holds files; harness evaluation writes into a new or empty "
            "folder and never replaces an existing one. Pass a new out=. Nothing was judged."
        )

    if base_rollouts is not None or candidate_rollouts is not None:
        # Rollouts already made: judged as handed in, nothing is run or served.
        if base_rollouts is None or candidate_rollouts is None:
            raise ActuatorRefusal(
                "Judging rollouts already made needs both base_rollouts and candidate_rollouts. "
                "Nothing was judged."
            )
        given = [
            name
            for name, value in (
                ("rollout_runner", rollout_runner),
                ("llm_url", llm_url),
                ("data", data),
                ("harness_patch", harness_patch),
            )
            if value is not None
        ]
        if given:
            raise ActuatorRefusal(
                f"{', '.join(given)} {'is' if len(given) == 1 else 'are'} not read when the "
                "rollouts are handed in (base_rollouts and candidate_rollouts): nothing is run. "
                "Leave them out, or leave the rollouts out to have Actuator run them. Nothing "
                "was judged."
            )
        arms = dict(effort_frontier) if isinstance(effort_frontier, Mapping) else None
        if effort_frontier_arms is not None:
            arms = dict(effort_frontier_arms)
        if arms is None and effort_frontier not in (None, False, "off"):
            raise ActuatorRefusal(
                f"effort_frontier={effort_frontier!r} with rollouts handed in needs the effort "
                "arms' rollouts too: pass effort_frontier_arms={'base_low': [...], ...}. "
                "Nothing was judged."
            )
        trained_reasoning = read_trained_reasoning(model) if Path(str(model)).exists() else None
        report = evaluate_harness_verdict(
            list(base_rollouts),
            list(candidate_rollouts),
            k_attempts=k,
            effort_frontier_arms=arms,
            trained_reasoning=trained_reasoning,
            # Rollouts handed in were judged at a setting only the caller knows: the one it names.
            evaluated_reasoning=reasoning_setting(asked_effort),
        )
        gate = evaluate_harness_ship_gate(report, strict=bool(strict_gate))
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "harness_verdict.json").write_text(
                json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    else:
        # Actuator runs the rollouts: the command line's path, which loads a run's adapter into
        # the model server and refuses before spending what it cannot judge.
        if effort_frontier_arms is not None or isinstance(effort_frontier, Mapping):
            raise ActuatorRefusal(
                "Effort arms' rollouts go with rollouts handed in (base_rollouts and "
                "candidate_rollouts). To have Actuator run the effort comparison, pass "
                "effort_frontier='full'. Nothing was judged."
            )
        if effort_frontier is None or effort_frontier is False:
            frontier = "off"
        elif effort_frontier is True:
            frontier = "full"
        else:
            frontier = str(effort_frontier).strip().lower()
        if frontier not in ("off", "full"):
            raise ActuatorRefusal(
                f"effort_frontier={effort_frontier!r} is not supported; pass 'off' or 'full' "
                "(also judge both models at low and at high reasoning effort). Nothing was judged."
            )
        if data is None or not str(data).strip():
            raise ActuatorRefusal(
                "evaluate(..., harness=NAME) needs the tasks: data=harbor:<owner/repo> or a "
                "local Harbor task folder. Nothing was judged."
            )
        if against is None or not str(against).strip():
            raise ActuatorRefusal(
                "evaluate(..., harness=NAME) judges the model against its original: pass "
                "against=<the original model (a model folder or owner/name)>. Nothing was judged."
            )
        from actuator.eval.cli import judge_in_harness

        created_tmp = out_dir is None
        target = (
            Path(tempfile.mkdtemp(prefix="actuator-harness-eval-"))
            if created_tmp
            else out_dir
        )
        try:
            report, gate, _verdict_path, _label = judge_in_harness(
                str(model),
                against=str(against),
                dataset=str(data),
                harness=str(harness),
                out=target,
                k_attempts=k,
                effort_frontier=frontier,
                reasoning_effort=asked_effort,
                llm_url=llm_url,
                harness_patch=harness_patch,
                strict_gate=bool(strict_gate),
                bridge=rollout_runner,
            )
        except BaseException:
            if created_tmp:
                with contextlib.suppress(OSError):
                    target.rmdir()
            raise
    payload = report.to_dict()
    p_text = f"p={report.p_value:.4g}" if report.p_value is not None else "p=n/a"
    summary = (
        f"Harness ({harness}) {report.verdict}: avg@{report.k_attempts} "
        f"{report.base_avg_at_k:.3f} -> {report.candidate_avg_at_k:.3f} "
        f"(delta {report.delta_avg_at_k:+.3f}, {p_text})"
        + (f". Warning: {report.reasoning_warning}" if report.reasoning_warning else "")
    )
    return Verdict(
        status=report.verdict,
        certified=bool(gate.certified),
        blocks_export=bool(gate.blocks_export),
        summary=summary,
        raw={**payload, "ship_gate": gate.as_dict()},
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
    bundle: bool = False,
    harness_patch: bool = False,
    acl_scope: str | None = None,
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
    """Export a trained model directory (or Hub ID) to GGUF/Ollama, merged 16-bit, vLLM, MLX, torchao, LoRA adapter, coupled delivery bundle, or harness patch."""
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
        "harness_patch"
        if harness_patch
        else "bundle"
        if bundle
        else "gguf"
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
    if not any(
        (gguf_enabled, merged, torchao_arg is not None, bool(vllm), mlx, adapter, bundle, harness_patch)
    ):
        gguf_enabled = True

    ns = argparse.Namespace(
        artifact=str(artifact),
        gguf=gguf_enabled,
        merged=merged,
        torchao=torchao_arg,
        vllm=vllm,
        mlx=mlx,
        adapter=adapter,
        bundle=bundle,
        harness_patch=harness_patch,
        acl_scope=acl_scope,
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
    overwrite: bool = False,
    resume: bool = False,
    allow_hub: bool | None = None,
    verbose: bool = False,
) -> Any:
    """Validate and execute a linear ``stages:`` or multi-step ``steps:`` pipeline recipe."""
    from actuator.recipes import pipeline as pipeline_mod
    from actuator.recipes import sequence, stages

    if isinstance(recipe, stages.PipelineRecipe):
        target_recipe = (
            recipe.model_copy(update={"model": str(model)}) if model is not None else recipe
        )
        return pipeline_mod.run_pipeline(
            target_recipe,
            out_dir=out,
            overwrite=overwrite,
            dry_run=dry_run,
            verbose=verbose,
        )

    if isinstance(recipe, Mapping) and stages.is_pipeline_document(recipe):
        payload = dict(recipe)
        if model is not None:
            payload["model"] = str(model)
        parsed_steps = stages.parse_pipeline_recipe(payload)
        return pipeline_mod.run_pipeline(
            parsed_steps,
            out_dir=out,
            overwrite=overwrite,
            dry_run=dry_run,
            verbose=verbose,
        )

    resolved_recipe: Any = recipe
    if isinstance(recipe, (str, Path)):
        candidate = Path(str(recipe))
        if not candidate.is_file():
            from actuator.recipes.catalog import fetch_catalog

            resolved_recipe = fetch_catalog(str(recipe))
        else:
            resolved_recipe = candidate

        if isinstance(resolved_recipe, Path) and resolved_recipe.is_file():
            import tomllib

            import yaml

            doc: Any = None
            try:
                raw_text = resolved_recipe.read_text(encoding="utf-8")
                doc = (
                    tomllib.loads(raw_text)
                    if resolved_recipe.suffix.lower() == ".toml"
                    else yaml.safe_load(raw_text)
                )
            except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError):
                doc = None
            if isinstance(doc, Mapping) and stages.is_pipeline_document(doc):
                if model is not None:
                    parsed_steps = stages.parse_pipeline_recipe(
                        {**dict(doc), "model": str(model)},
                        source=str(resolved_recipe),
                    )
                    return pipeline_mod.run_pipeline(
                        parsed_steps,
                        out_dir=out,
                        overwrite=overwrite,
                        dry_run=dry_run,
                        verbose=verbose,
                    )
                return pipeline_mod.run_pipeline(
                    resolved_recipe,
                    out_dir=out,
                    overwrite=overwrite,
                    dry_run=dry_run,
                    verbose=verbose,
                )

    return sequence.run_pipeline_recipe(
        resolved_recipe,
        out=out,
        model_override=str(model) if model is not None else None,
        calibration_override=str(calibration_data) if calibration_data is not None else None,
        eval_override=str(eval_data) if eval_data is not None else None,
        export_anyway=export_anyway,
        dry_run=dry_run,
        overwrite=overwrite,
        resume=resume,
        allow_hub=(not dry_run) if allow_hub is None else allow_hub,
    )


def convert(
    model: str | Path,
    *,
    out: str | Path,
    preset: str = "standard",
    full_attn_ratio: float | None = None,
    full_attn_layers: Sequence[int] | str | None = None,
    stage2_mode: str = "full",
    dtype: str = "bf16",
    device: str | None = None,
    stage1_tokens: int | str | None = None,
    stage2_tokens: int | str | None = None,
    chat_tokens: int | str | None = None,
    web_data: str | Path | None = None,
    chat_data: str | Path | None = None,
    eval_data: str | Path | None = None,
    chat_share: float = 0.10,
    seed: int = 42,
    skip_chat_check: bool = False,
    skip_niah: bool = False,
    skip_judge: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Convert a dense transformer into a native ``Qwen3_5ForCausalLM`` hybrid (RADLADS).

    Set ``dry_run=True`` to inspect the conversion plan and memory fit without loading weights.
    """
    from actuator.doors import convert_cli, data_file
    from actuator.doors.convert import (
        PRESETS,
        ConvertConfig,
        parse_tokens,
        plan_conversion,
    )
    from actuator.errors import ActuatorRefusal

    if preset not in PRESETS:
        raise ActuatorRefusal(
            f"convert: unknown preset {preset!r}; expected one of {sorted(PRESETS)}."
        )
    if full_attn_ratio is not None and full_attn_layers is not None:
        raise ActuatorRefusal(
            "convert: full_attn_ratio and full_attn_layers are mutually exclusive; pass one or neither."
        )

    parsed_layers: tuple[int, ...] | None
    if full_attn_layers is None:
        parsed_layers = None
    elif isinstance(full_attn_layers, str):
        parsed_layers = convert_cli._parse_int_csv(full_attn_layers, "full_attn_layers")
    else:
        items = list(full_attn_layers)
        if not items:
            raise ActuatorRefusal(
                "convert: full_attn_layers must contain at least one non-negative integer."
            )
        parsed_list: list[int] = []
        for idx in items:
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise ActuatorRefusal(
                    f"convert: full_attn_layers entries must be non-negative integers, got {idx!r}."
                )
            parsed_list.append(int(idx))
        parsed_layers = tuple(parsed_list)
    if parsed_layers is not None and any(idx < 0 for idx in parsed_layers):
        raise ActuatorRefusal(
            f"convert: every entry in full_attn_layers must be >= 0, got {list(parsed_layers)}."
        )

    preset_cfg = PRESETS[preset]
    out_path = Path(out)
    resolved_eval = data_file(str(eval_data) if eval_data is not None else None)
    cfg = ConvertConfig(
        model=str(model),
        out=out_path,
        preset=preset,
        distill_data=str(web_data) if web_data is not None else None,
        chat_data=str(chat_data) if chat_data is not None else None,
        chat_share=chat_share,
        data=resolved_eval,
        full_attn_ratio=0.25 if full_attn_ratio is None else float(full_attn_ratio),
        full_attn_layers=parsed_layers,
        stage1_tokens=(
            preset_cfg["stage1_tokens"]
            if stage1_tokens is None
            else parse_tokens(stage1_tokens, "stage1_tokens")
        ),
        stage1_seq_len=preset_cfg["stage1_seq_len"],
        stage1_batch=preset_cfg["stage1_batch"],
        stage2_tokens=(
            preset_cfg["stage2_tokens"]
            if stage2_tokens is None
            else parse_tokens(stage2_tokens, "stage2_tokens")
        ),
        stage2_seq_len=preset_cfg["stage2_seq_len"],
        stage2_batch=preset_cfg["stage2_batch"],
        stage2_mode=stage2_mode,
        chat_tokens=(
            preset_cfg["chat_tokens"]
            if chat_tokens is None
            else parse_tokens(chat_tokens, "chat_tokens")
        ),
        chat_seq_len=preset_cfg["chat_seq_len"],
        chat_batch=preset_cfg["chat_batch"],
        dtype="bf16" if dtype == "auto" else dtype,
        device=None if device in (None, "auto") else device,
        seed=seed,
    )
    cfg.validate()

    ns = argparse.Namespace(
        model=str(model),
        out=str(out_path),
        resume=False,
        distill_data=cfg.distill_data,
        chat_data=cfg.chat_data,
        skip_chat_check=skip_chat_check,
        skip_niah=skip_niah,
        skip_judge=skip_judge,
    )
    convert_cli._leak_check(ns, resolved_eval)

    if dry_run:
        return plan_conversion(cfg)

    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK

    out_path, holds = convert_cli._out_dir(ns)
    cfg.out = out_path
    if holds == "finished":
        gates = convert_cli._read(out_path / "gates.json")
        if gates is not None:
            manifest = convert_cli._read(out_path / "convert_manifest.json") or {}
            model_dir = out_path / "model"
            blocked = list(gates.get("blocked") or [])
            return {
                "out": str(out_path),
                "model_dir": str(model_dir),
                "exit_code": EXIT_BLOCKED if blocked else EXIT_OK,
                "blocked": blocked,
                "gates": gates,
                "manifest": manifest,
            }

    with convert_cli._only_run(out_path):
        if holds == "restart":
            convert_cli._start_over(out_path)
        rc = convert_cli._convert_and_check(ns, out_path, cfg, resolved_eval)
    manifest = convert_cli._read(out_path / "convert_manifest.json") or {}
    gates = convert_cli._read(out_path / "gates.json") or {}
    model_dir = out_path / "model"
    return {
        "out": str(out_path),
        "model_dir": str(model_dir),
        "exit_code": rc,
        "blocked": list(gates.get("blocked") or []),
        "gates": gates,
        "manifest": manifest,
    }


def merge(
    config: str | Path | None = None,
    *,
    out: str | Path,
    data: str | Path | None = None,
    mode: str | None = None,
    adapters: Sequence[str | Path] | None = None,
    weights: Sequence[float] | float | None = None,
    method: str = "cat",
    svd_rank: int | None = None,
    target_acl_scope: str | None = None,
    max_lora_rank: int | None = None,
    allow_rslora_rescale: bool = False,
) -> RunResult:
    """Merge checkpoints via mergekit YAML, or compose LoRA adapters (``lora_soup`` / ``super_adapter``)."""
    out_path = Path(out)
    resolved_mode = (mode.strip().lower() if isinstance(mode, str) and mode.strip() else None)
    if resolved_mode is None and adapters is not None:
        resolved_mode = "lora_soup"

    if resolved_mode in ("lora_soup", "super_adapter"):
        from actuator.doors.adapters import compose_lora_soup, compose_super_adapter
        from actuator.errors import ActuatorRefusal

        if not adapters:
            raise ActuatorRefusal(
                f"merge(mode={resolved_mode!r}) requires a non-empty sequence of adapter paths."
            )
        adapter_list = [Path(a) for a in adapters]
        if resolved_mode == "lora_soup":
            if weights is None:
                weight_list = [1.0 / len(adapter_list)] * len(adapter_list)
            elif isinstance(weights, (int, float)):
                weight_list = [float(weights)] * len(adapter_list)
            else:
                weight_list = [float(w) for w in weights]
            if method not in ("cat", "svd"):
                raise ActuatorRefusal(
                    f"merge(mode='lora_soup') method must be 'cat' or 'svd', got {method!r}."
                )
            manifest = compose_lora_soup(
                adapter_list,
                weights=weight_list,
                out_dir=out_path,
                method=method,  # type: ignore[arg-type]
                svd_rank=svd_rank,
                target_acl_scope=target_acl_scope,
                max_lora_rank=max_lora_rank,
                allow_rslora_rescale=allow_rslora_rescale,
            )
        else:
            if weights is None:
                uniform_weight = 0.5
            elif isinstance(weights, (int, float)):
                uniform_weight = float(weights)
            else:
                seq = [float(w) for w in weights]
                if not seq:
                    uniform_weight = 0.5
                elif all(abs(w - seq[0]) <= 1e-9 for w in seq):
                    uniform_weight = seq[0]
                else:
                    raise ActuatorRefusal(
                        "merge(mode='super_adapter') applies one uniform weight across adapters; "
                        "pass a single float weight or use mode='lora_soup' for per-adapter weights."
                    )
            manifest = compose_super_adapter(
                adapter_list,
                weight=uniform_weight,
                out_dir=out_path,
                target_acl_scope=target_acl_scope,
                max_lora_rank=max_lora_rank,
                allow_rslora_rescale=allow_rslora_rescale,
            )
        summary = (
            f"Composed {len(adapter_list)} adapters via {resolved_mode} "
            f"(effective_rank={manifest.get('effective_rank')}, acl_scope={manifest.get('acl_scope')})."
        )
        return RunResult(
            out_dir=out_path,
            exit_code=0,
            verdict=Verdict(status="not_evaluated", summary=summary, raw=manifest),
            artifact=out_path,
            receipt=manifest,
        )

    if resolved_mode not in (None, "mergekit"):
        from actuator.errors import ActuatorRefusal

        raise ActuatorRefusal(
            f"merge(mode={mode!r}) is not supported; use None/'mergekit', 'lora_soup', or 'super_adapter'."
        )
    if config is None:
        from actuator.errors import ActuatorRefusal

        raise ActuatorRefusal(
            "merge() requires a mergekit YAML config path, or mode='lora_soup'|'super_adapter' with adapters=[...]."
        )

    from actuator.doors import merge_cli

    ns = argparse.Namespace(
        config=str(config),
        out=str(out),
        data=str(data) if data is not None else None,
    )
    code = merge_cli.run(ns)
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
    method: str = "orthogonal",
    mode: str = "refusal",
    output: str | None = None,
    trials: int | None = None,
    rank: int | None = None,
    biproject: bool = True,
    norm_preserve: bool = True,
    heal: bool = False,
    heal_steps: int = 30,
    steps: int | None = None,
    lr: float | None = None,
    var_keep: float | None = None,
    ipo_tau: float | None = None,
    dpo_beta: float | None = None,
    dpop_weight: float | None = None,
    lambda_kl: float | None = None,
    ans_window: int | None = None,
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
        method=method,
        mode=mode,
        output=output,
        trials=trials,
        rank=rank,
        no_biproject=not biproject,
        no_norm_preserve=not norm_preserve,
        heal=heal,
        heal_steps=heal_steps,
        steps=steps,
        lr=lr,
        var_keep=var_keep,
        ipo_tau=ipo_tau,
        dpo_beta=dpo_beta,
        dpop_weight=dpop_weight,
        lambda_kl=lambda_kl,
        ans_window=ans_window,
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
_HARNESS_COMPAT_KWARGS = frozenset(
    {"hardware", "strict_unshipped", "has_reflection_lm", "check_task_sets"}
)


def _validate_sequence_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Translate harness-style ``hardware=...`` kwargs into ``validate_sequence`` kwargs."""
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
            if kind == "gpu":
                kind = "cuda"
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
            gpu_ids = tuple(f"GPU-{i}" for i in range(gpu_count)) if kind == "cuda" else ()
            caps = tuple(cc for _ in range(gpu_count)) if kind == "cuda" else ()
            call_kw["machine"] = Machine(kind=kind, gpu_ids=gpu_ids, card_compute_cap=caps)
    return call_kw


def check_compatibility(
    target: Any = None,
    **kwargs: Any,
) -> Any:
    """Validate a transform chain, block name, catalog/file recipe, pipeline, or export request."""
    from actuator.errors import ActuatorRefusal
    from actuator.recipes import compat, sequence, stages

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
    if isinstance(target, sequence.PipelineRecipe) or (
        isinstance(target, Mapping) and sequence.is_pipeline_document(target)
    ):
        return compat.validate_sequence(
            sequence.load_pipeline_recipe(target),
            **_validate_sequence_kwargs(kwargs),
        )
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
            return compat.validate_sequence(
                sequence.load_pipeline_recipe(doc),
                **_validate_sequence_kwargs(kwargs),
            )
        if stages.is_pipeline_document(doc) or any(k in kwargs for k in _HARNESS_COMPAT_KWARGS):
            return compat.check_compatibility(doc, **kwargs)
        call_kw = dict(kwargs)
        call_kw.pop("allow_hub", None)
        return compat.validate_recipe_compatibility(doc, **call_kw)

    if target is not None:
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
    if name in ("EpisodicChatSession", "EpisodicMemory", "MemoryRecord"):
        from actuator.adapters.inference import episodic_memory

        return getattr(episodic_memory, name)
    if name == "CompressedKVCache":
        from actuator.adapters.inference.kv_cache import CompressedKVCache

        return CompressedKVCache
    if name in ("patch_chunked_moe_mlp", "unpatch_chunked_moe_mlp"):
        from actuator.adapters.trl.fastpath import moe

        return getattr(moe, name)
    if name == "detect_local_clis":
        from actuator.eval.providers import detect_local_clis

        return detect_local_clis
    if name == "parse_pipeline_recipe":
        from actuator.recipes.stages import parse_pipeline_recipe

        return parse_pipeline_recipe
    if name == "load_traces":
        from actuator.harness.traces import load_traces

        return load_traces
    if name == "repair_traces":
        from actuator.harness.trace_repair import build_trace_repair_dataset

        return build_trace_repair_dataset
    if name == "run_skillopt_sleep":
        from actuator.harness.skillopt_sleep import run_skillopt_sleep

        return run_skillopt_sleep
    if name == "run_swarm_rollouts":
        from actuator.harness.swarm_board import run_swarm_rollouts

        return run_swarm_rollouts
    if name == "import_swarm_traces":
        from actuator.data.traces import import_swarm_traces

        return import_swarm_traces
    if name == "run_swarm_eval":
        from actuator.eval.swarm_eval import run_swarm_eval

        return run_swarm_eval
    if name == "group_judge_reward":
        from actuator.probes.group_judge import group_judge_reward

        return group_judge_reward
    if name in ("synthesize_tasks", "verify_synthesized_task"):
        from actuator.harness import task_synth

        return getattr(task_synth, name)
    if name in (
        "company_brain_consolidate",
        "company_brain_ingest",
        "company_brain_query",
        "company_brain_revoke",
    ):
        from actuator import company_brain

        return getattr(company_brain, name)
    if name == "run_forge":
        from actuator.harness.forge import run_forge

        return run_forge
    if name == "plan_recipe":
        from actuator.recipes.plan import plan_recipe

        return plan_recipe
    if name == "export_kernel_kit":
        from actuator.actuators.export import export_kernel_kit

        return export_kernel_kit
    if name == "export_tokenizer_kit":
        from actuator.actuators.export import export_tokenizer_kit

        return export_tokenizer_kit
    if name == "adapt_vocab":
        from actuator.compress.vocab_adapt import adapt_tokenizer

        return adapt_tokenizer
    if name in ("load_cartridge", "load_cartridge_prefix"):
        from actuator.adapters.specialist.cartridge import load_cartridge_prefix

        return load_cartridge_prefix
    if name == "compose_soft_prompts":
        from actuator.compress.soft_prompt import compose_soft_prompts

        return compose_soft_prompts
    if name == "open_reward_head":
        from actuator.adapters.specialist.reward_head import open_reward_head

        return open_reward_head
    if name == "TrainerApiClient":
        from actuator.trainer_api.client import TrainerApiClient

        return TrainerApiClient
    if name == "run_triaxis_coopt":
        from actuator.harness.triaxis import run_triaxis_coopt

        return run_triaxis_coopt
    if name == "evaluate_multi_harness_generalization":
        from actuator.eval.multi_harness import evaluate_multi_harness_generalization

        return evaluate_multi_harness_generalization
    if name == "verify_mlx_kernel":
        from actuator.kernels.mlx_backend import verify_mlx_kernel

        return verify_mlx_kernel
    if name == "AllotropeKVSlab":
        from actuator.adapters.mlx.allotrope import AllotropeKVSlab

        return AllotropeKVSlab
    if name == "SoloSpecDecoder":
        from actuator.adapters.mlx.solospec import SoloSpecDecoder

        return SoloSpecDecoder
    if name in ("detect_doom_loop", "build_antidoom_pairs"):
        from actuator.adapters.trl import antidoom

        return getattr(antidoom, name)
    if name == "GracefulRewardWrapper":
        from actuator.probes.abstention import GracefulRewardWrapper

        return GracefulRewardWrapper
    if name == "recover_lm_head_self_distill_torch":
        from actuator.compress.lm_head_recovery import recover_lm_head_self_distill_torch

        return recover_lm_head_self_distill_torch
    if name == "RalJudgeController":
        from actuator.adapters.trl.ral_judge import RalJudgeController

        return RalJudgeController
    if name == "fit_boost_weights":
        from actuator.data.boost_weighting import fit_boost_weights

        return fit_boost_weights
    if name in ("decision", "router", "ContractMismatch", "IntegrityError"):
        from actuator.adapters.specialist import runtime as specialist_runtime

        if name == "decision":
            return specialist_runtime.open_decision
        if name == "router":
            return specialist_runtime.open_router
        return getattr(specialist_runtime, name)
    if name == "eval":
        return evaluate
    if name == "__version__":
        return version() or "unknown"
    raise AttributeError(f"module 'actuator' has no attribute {name!r}")
