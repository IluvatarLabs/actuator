"""Per-block validation for training, surgery, conversion, rotation, pruning, and exporters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from actuator.recipes.compat._artifacts import _check_data_overlap
from actuator.recipes.compat._rules_transform_export import (
    _val_export_gguf,
    _val_export_mlx,
    _val_export_torchao,
    _val_export_vllm,
)
from actuator.recipes.compat._rules_transform_modify import (
    _val_convert,
    _val_merge,
    _val_prune,
    _val_prune_gguf,
    _val_rotate,
    _val_slice_mlp,
    _val_soft_prompt_compose,
    _val_surgery,
    _val_trim_vocab,
)
from actuator.recipes.compat._rules_transform_train import (
    _add,
    _val_train,
    _val_vocab_adapt,
)
from actuator.recipes.compat.traits import (
    ModelTraits,
    _norm_artifact_kind,
    _normalize_kv,
    _resolve_host,
)
from actuator.recipes.contracts import (
    BLOCKS,
    GGUF_KV_DTYPES,
    MLX_KV_DTYPES,
    UNAVAILABLE_BLOCKS,
    VLLM_KV_DTYPES,
    CompatIssue,
    CompatReport,
    worst_state,
)
from actuator.recipes.hardware import Machine

_VALIDATE_BLOCK_KWARGS = frozenset(
    {
        "export_anyway",
        "calibration_data",
        "eval_data",
        "host_os",
        "host_arch",
        "has_reference_16bit",
        "basis_rotated",
        "embeddings_untied",
        "experts_pruned",
        "last_export_runtime",
        "last_export_kv_quant",
        "require_data",
        "has_prior_train",
        "allow_unavailable",
    }
)


def validate_block(
    block: str,
    traits: ModelTraits,
    *,
    options: Mapping[str, Any] | None = None,
    machine: Machine | None = None,
    **kwargs: Any,
) -> CompatReport:
    """Validate one block against model traits, options, hardware, and pipeline state."""
    unknown = set(kwargs) - _VALIDATE_BLOCK_KWARGS
    if unknown:
        raise TypeError(f"validate_block() got unexpected keyword argument(s): {sorted(unknown)}")
    if block not in BLOCKS:
        return CompatReport(
            state="incompatible",
            issues=(
                CompatIssue(
                    state="incompatible",
                    code="unknown_block",
                    block=block,
                    message=f"Unknown block {block!r}.",
                    remedy=f"Use one of the registered blocks: {', '.join(sorted(BLOCKS))}.",
                    facts={"block": block, "known_blocks": sorted(BLOCKS)},
                ),
            ),
        )
    opts = dict(options or {})
    resolved_machine, os_name, arch_name = _resolve_host(
        machine, kwargs.get("host_os"), kwargs.get("host_arch")
    )
    ctx = {
        "machine": resolved_machine,
        "os_name": os_name,
        "arch_name": arch_name,
        "export_anyway": bool(kwargs.get("export_anyway", False)),
        "calibration_data": kwargs.get("calibration_data"),
        "eval_data": kwargs.get("eval_data"),
        "has_reference_16bit": bool(kwargs.get("has_reference_16bit", False)),
        "basis_rotated": bool(kwargs.get("basis_rotated", False)),
        "embeddings_untied": bool(kwargs.get("embeddings_untied", False)),
        "experts_pruned": bool(kwargs.get("experts_pruned", False)),
        "last_export_runtime": kwargs.get("last_export_runtime"),
        "last_export_kv_quant": kwargs.get("last_export_kv_quant"),
        "require_data": bool(kwargs.get("require_data", True)),
        "has_prior_train": bool(kwargs.get("has_prior_train", False)),
        "allow_unavailable": bool(kwargs.get("allow_unavailable", False)),
    }
    issues: list[CompatIssue] = []
    _check_block_contract_gates(block, traits, opts, ctx, issues)
    dispatch = {
        "train": _val_train,
        "merge": _val_merge,
        "surgery": _val_surgery,
        "convert": _val_convert,
        "rotate": _val_rotate,
        "prune": _val_prune,
        "prune_gguf": _val_prune_gguf,
        "slice_mlp": _val_slice_mlp,
        "trim_vocab": _val_trim_vocab,
        "vocab_adapt": _val_vocab_adapt,
        "soft_prompt_compose": _val_soft_prompt_compose,
        "export-gguf": _val_export_gguf,
        "export-vllm": _val_export_vllm,
        "export-mlx": _val_export_mlx,
        "export-torchao": _val_export_torchao,
        "recover-eora": _val_recover_eora,
        "eval-quantized": _val_eval_quantized,
    }
    fn = dispatch.get(block)
    if fn:
        fn(block, traits, opts, ctx, issues)
    if ctx["experts_pruned"] and block in {
        "export-gguf",
        "export-vllm",
        "export-mlx",
        "export-torchao",
    }:
        _add(
            issues,
            "ordered",
            "ordered_prune_before_export",
            block,
            "MoE expert pruning runs on 16-bit weights before quantization/export.",
            "Keep `prune` strictly before `export`.",
        )
    return CompatReport(state=worst_state(issues), issues=tuple(issues))


def _check_block_contract_gates(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    contract = BLOCKS[block]
    machine = ctx["machine"]
    os_name = ctx["os_name"]
    arch_name = ctx["arch_name"]
    if block in UNAVAILABLE_BLOCKS and not ctx["allow_unavailable"]:
        _add(
            issues,
            "incompatible",
            "unsupported_stage",
            block,
            f"Stage `{block}` is not yet available in this release.",
            f"Remove `{block}` from the pipeline recipe or supply a custom stage executor.",
            {"block": block},
        )
    if traits.offline_missing:
        _add(
            issues,
            "incompatible",
            "offline_missing",
            block,
            traits.offline_reason or f"{traits.source} is unavailable offline.",
            (
                "Connect to the network and disable HF_HUB_OFFLINE/ACTUATOR_OFFLINE, or "
                "point to a locally cached model directory."
            ),
            {"source": traits.source},
        )
    if traits.blocked_run_dir and contract.requires_unblocked_gate and not ctx["export_anyway"]:
        _add(
            issues,
            "incompatible",
            "ship_gate_blocked",
            block,
            (
                f"The Ship-Gate of run {traits.blocked_run_dir} blocked its export, so {block}"
                f" refuses to consume {traits.source}."
            ),
            (
                f"Inspect the verdict with `actuator explain {traits.blocked_run_dir}` or "
                "pass --export-anyway / export_anyway=True."
            ),
            {"blocked_run_dir": traits.blocked_run_dir, "source": traits.source},
        )
    ov = _check_data_overlap(
        ctx["calibration_data"] or opts.get("calibration_data"),
        ctx["eval_data"] or opts.get("eval_data") or opts.get("data"),
        block=block,
    )
    if ov:
        issues.append(ov)
    norm_kind = _norm_artifact_kind(traits.artifact_kind)
    norm_acc = {_norm_artifact_kind(a) for a in contract.accepts}
    tr_eng = (
        opts.get("engine")
        if opts.get("engine") is not None
        else (opts["training"].get("engine") if isinstance(opts.get("training"), Mapping) else None)
    )
    if norm_kind not in norm_acc and not (
        block == "train" and norm_kind == "mlx" and str(tr_eng or "").strip().lower() == "mlx"
    ):
        if norm_kind == "peft-adapter" and "hf-16bit" in norm_acc:
            code = "unmerged_adapter"
            rem = (
                "Insert a `merge` stage (or run `actuator export <adapter> --merged`) to "
                f"fold the LoRA adapter into 16-bit weights before `{block}`."
            )
        elif block == "recover-eora":
            code = "artifact_kind_mismatch"
            rem = (
                "Run `export` with `runtime: vllm` first so `recover-eora` receives a "
                "compressed-tensors checkpoint paired with a 16-bit HF reference."
            )
        elif block == "surgery":
            code = "surgery_on_quantized_weights"
            rem = "Run surgery on 16-bit HF weights before export."
        elif block == "convert":
            code = "compat_conflict"
            rem = (
                "Architecture conversion requires unquantized 16-bit Hugging Face weights "
                "(BF16/FP16/FP32). Run `convert` before quantization or export."
            )
        elif norm_kind == "cartridge-bundle" and block in {
            "export-gguf",
            "export-lora-gguf",
            "export-vllm",
            "export-mlx",
            "export-torchao",
        }:
            code = "cartridge_unsupported_target"
            rem = "Soft-prompt cartridge bundles support Hugging Face inputs_embeds serving only."
        else:
            code = "artifact_kind_mismatch"
            rem = (
                f"`{block}` accepts {sorted(contract.accepts)}; run it on a 16-bit HF "
                f"checkpoint before converting to {traits.artifact_kind}."
            )
        _add(
            issues,
            "incompatible",
            code,
            block,
            (
                f"`{block}` accepts {sorted(contract.accepts)} artifacts, but received "
                f"{traits.artifact_kind!r}."
            ),
            rem,
            {"received": traits.artifact_kind, "accepted": sorted(contract.accepts)},
        )
    if traits.is_reward_model and block in {
        "export-gguf",
        "export-vllm",
        "export-mlx",
        "export-torchao",
        "convert",
        "rotate",
        "prune",
    }:
        _add(
            issues,
            "incompatible",
            "model_unsupported",
            block,
            (
                f"{traits.source} is a sequence-classification reward model, which is not "
                f"supported by `{block}`."
            ),
            "Use the reward model directly with GRPO (`rm:<path>`) or export its adapter.",
            {"architectures": list(traits.architectures), "task_type": traits.adapter_task_type},
        )
    if traits.has_processor and block in {
        "export-gguf",
        "export-vllm",
        "export-mlx",
        "export-torchao",
        "convert",
    }:
        if block == "export-gguf" and (
            opts.get("text_only") is True or opts.get("trim_vocab") is not None
        ):
            _add(
                issues,
                "degraded",
                "vlm_text_only_gguf_export",
                block,
                (
                    f"{traits.source} holds a vision/multimodal processor; text-only GGUF "
                    "export drops the vision tower and image processor."
                ),
                (
                    "Serve the merged multimodal checkpoint in transformers if image inputs "
                    "are required."
                ),
                {"source": traits.source, "text_only": True},
            )
        else:
            _add(
                issues,
                "incompatible",
                "images_unsupported",
                block,
                (
                    f"{traits.source} holds a vision/multimodal processor, and `{block}` "
                    "exports text-only weights without the image processor."
                ),
                "Serve the merged multimodal checkpoint in transformers or export its adapter.",
                {"source": traits.source},
            )
    if "darwin-arm64" in contract.allowed_hosts and not (
        machine.kind == "mps" or (os_name == "darwin" and arch_name == "arm64")
    ):
        _add(
            issues,
            "incompatible",
            "engine_unavailable",
            block,
            (
                f"`{block}` requires an Apple Silicon Mac (Darwin arm64 / MPS), not {os_name}/"
                f"{arch_name} ({machine.kind})."
            ),
            "Run on an Apple Silicon Mac, or use `export-gguf` or `export-vllm` instead.",
            {"host_os": os_name, "host_arch": arch_name, "machine_kind": machine.kind},
        )
    if "linux-x86_64" in contract.allowed_hosts and not (
        os_name == "linux" and arch_name in {"x86_64", "amd64"}
    ):
        _add(
            issues,
            "incompatible",
            "engine_unavailable",
            block,
            f"`{block}` requires Linux x86_64, not {os_name}/{arch_name}.",
            "Run on a Linux x86_64 machine, or export to `gguf` or `mlx` on this host.",
            {"host_os": os_name, "host_arch": arch_name},
        )
    if "linux-cuda" in contract.allowed_hosts and not (
        os_name == "linux" and machine.kind == "cuda"
    ):
        _add(
            issues,
            "incompatible",
            "engine_unavailable",
            block,
            f"`{block}` requires Linux with an NVIDIA CUDA GPU, not {os_name}/{machine.kind}.",
            f"Run `{block}` on a Linux host with an NVIDIA CUDA GPU.",
            {"host_os": os_name, "machine_kind": machine.kind},
        )


def _val_recover_eora(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    if not ctx["has_reference_16bit"] and not opts.get("against"):
        _add(
            issues,
            "incompatible",
            "eora_missing_reference_16bit",
            block,
            (
                "`recover-eora` requires both the quantized `compressed-tensors` checkpoint "
                "and its paired 16-bit HF reference model."
            ),
            (
                "Run `recover` after a 16-bit -> `export` (`runtime: vllm`) pipeline stage "
                "or pass `--against <base_16bit>`."
            ),
            {"has_reference_16bit": ctx["has_reference_16bit"]},
        )
    if traits.is_moe:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                "`recover-eora` is strictly gated to dense quantized + LoRA linear layers "
                "and refuses Mixture-of-Experts models."
            ),
            "Use `recover-eora` on dense models only.",
            {"is_moe": True, "model_type": traits.model_type},
        )
    rank = opts.get("rank")
    if rank is not None and (isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0):
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            f"`recover-eora` rank must be a positive integer, got {rank!r}.",
            "Set `rank` to a positive integer (e.g. 64).",
            {"rank": rank},
        )
    tikh = opts.get("tikhonov")
    if tikh is not None and (
        isinstance(tikh, bool) or not isinstance(tikh, (int, float)) or tikh <= 0
    ):
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            f"`recover-eora` tikhonov damping must be positive, got {tikh!r}.",
            "Set `tikhonov` to a small positive value (e.g. 1e-4).",
            {"tikhonov": tikh},
        )
    adp = opts.get("adapter_dir")
    if adp:
        qdir = opts.get("quantized_dir")
        if qdir:
            from actuator.compress.eora import verify_eora_binding

            ok, reason = verify_eora_binding(adp, qdir)
            if not ok:
                _add(
                    issues,
                    "incompatible",
                    "eora_digest_mismatch",
                    block,
                    reason,
                    "Re-run `actuator compress recover` against the current quantized checkpoint.",
                    {"adapter_dir": str(adp), "quantized_dir": str(qdir)},
                )


def _val_eval_quantized(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    q_specs = frozenset({"quantized", "long-context", "agent-env"})
    q_kinds = frozenset({"gguf", "compressed-tensors", "mlx", "torchao"})
    has_beh = bool(
        any(
            opts.get(k)
            for k in (
                "behavioral_checks",
                "criteria",
                "rubric",
                "canary",
                "redteam",
                "redteam_pack",
            )
        )
    )
    raw_ev = opts.get("eval")
    if raw_ev is None:
        specs: tuple[str, ...] = () if has_beh else ("quantized",)
    elif isinstance(raw_ev, str):
        specs = tuple(p.strip() for p in raw_ev.split(",") if p.strip())
    elif isinstance(raw_ev, Sequence):
        specs = tuple(p.strip() for item in raw_ev for p in str(item).split(",") if p.strip())
    else:
        specs = ()
    has_q = any(s.lower() in q_specs for s in specs)
    others = [s for s in specs if s.lower() not in q_specs]
    if not specs and not has_beh:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                "`eval` stage must name at least one evaluation spec (for example "
                "`quantized`) or `behavioral_checks`."
            ),
            "Set `eval: quantized`, a benchmark name, or `behavioral_checks`.",
            {"eval": raw_ev},
        )
    elif has_q and others:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                f"Quantized evaluation ({', '.join(s for s in specs if s.lower() in q_specs)}"
                f") cannot be mixed with {', '.join(others)} in a single `eval` stage."
            ),
            (
                "Split quantized evaluation specs and non-quantized benchmarks into separate "
                "`eval` stages."
            ),
            {"eval": list(specs), "others": others},
        )
    elif traits.artifact_kind in q_kinds and not has_q:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                f"Quantized artifact kind {traits.artifact_kind!r} only supports quantized "
                "evaluation specs (`quantized`, `long-context`, `agent-env`), got "
                f"{', '.join(specs) or 'behavioral_checks'}."
            ),
            "Set `eval: quantized` on this `eval` stage.",
            {"artifact_kind": traits.artifact_kind, "eval": list(specs)},
        )
    runtime = str(opts.get("runtime") or "auto").strip().lower()
    if runtime == "auto":
        runtime = ctx["last_export_runtime"] or {
            "gguf": "gguf",
            "compressed-tensors": "vllm",
            "mlx": "mlx",
            "torchao": "torchao",
        }.get(traits.artifact_kind, "auto")
    kv = _normalize_kv(opts.get("kv_quant"))
    allowed_map = {"gguf": GGUF_KV_DTYPES, "vllm": VLLM_KV_DTYPES, "mlx": MLX_KV_DTYPES}
    if kv is not None and runtime in allowed_map and kv not in allowed_map[runtime]:
        _add(
            issues,
            "incompatible",
            "kv_quant_unsupported_runtime",
            block,
            f"Evaluation runtime {runtime!r} does not support `kv_quant={kv!r}`.",
            f"Use a KV dtype supported by {runtime}: {sorted(allowed_map[runtime])}.",
            {"runtime": runtime, "kv_quant": kv, "allowed": sorted(allowed_map[runtime])},
        )
    exp_kv = _normalize_kv(ctx["last_export_kv_quant"])
    if exp_kv is not None and kv != exp_kv:
        _add(
            issues,
            "degraded",
            "kv_quant_eval_mismatch",
            block,
            (
                f"Upstream export configured `kv_quant={exp_kv!r}`, but `eval` runs with "
                f"`kv_quant={kv!r}`."
            ),
            f"Set `kv_quant: {exp_kv}` on the `eval` stage to match the export.",
            {"export_kv_quant": exp_kv, "eval_kv_quant": kv},
        )
