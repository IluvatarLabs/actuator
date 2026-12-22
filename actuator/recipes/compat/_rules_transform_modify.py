"""Model merge, surgery, conversion, rotation, pruning, slicing, and composition block rules."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.compat._artifacts import _local_run_has_train_rows
from actuator.recipes.compat._rules_transform_train import _add
from actuator.recipes.compat.rules_compose import (
    _CONVERT_SUPPORTED_HIDDEN_ACTS,
    _check_mlp_slicing,
    _check_moe_pruning,
    _check_vocab_trim,
)
from actuator.recipes.compat.traits import ModelTraits, _is_power_of_two
from actuator.recipes.contracts import (
    _HYBRID_MODEL_TYPE_TOKENS,
    CompatibilityFinding,
    CompatIssue,
)

_HERETIC_RESERVED_PARAMS = frozenset(
    {
        "model",
        "model_commit",
        "save_directory",
        "model_action",
        "export_strategy",
        "checkpoint_action",
    }
)
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SPELLBREAKER_FIELDS = (
    "steps",
    "lr",
    "var_keep",
    "ipo_tau",
    "dpo_beta",
    "dpop_weight",
    "lambda_kl",
    "ans_window",
)
_SURGERY_QUANT_METHODS = frozenset(
    {
        "bitsandbytes",
        "nf4",
        "fp4",
        "bnb",
        "gptq",
        "awq",
        "fp8",
        "fbgemm_fp8",
        "mxfp4",
        "compressed-tensors",
        "torchao",
        "mlx",
        "quanto",
        "hqq",
        "aqlm",
        "eetq",
    }
)


def _extend_compat_findings(
    issues: list[CompatIssue],
    block: str,
    findings: Sequence[CompatibilityFinding],
    facts: Mapping[str, Any] | None = None,
) -> None:
    for sf in findings:
        issues.append(
            CompatIssue(
                state=sf.state,
                code=sf.code,
                block=block,
                message=sf.message,
                remedy=sf.remedy,
                facts=dict(facts) if facts is not None else {},
            )
        )


def _val_merge(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    mode = str(opts.get("mode") or "adapter").strip().lower()
    if mode == "mergekit" and traits.artifact_kind == "peft-adapter":
        _add(
            issues,
            "incompatible",
            "unmerged_adapter",
            block,
            (
                "`merge` with `mode: mergekit` requires 16-bit HF weights, not an unmerged "
                "LoRA adapter."
            ),
            "Insert a `merge` stage with `mode: adapter` first, then run `mode: mergekit`.",
            {"mode": mode, "artifact_kind": traits.artifact_kind},
        )
    else:
        if mode == "adapter":
            ignored = [
                f for f in ("method", "weight", "config", "base_model") if opts.get(f) is not None
            ]
            if ignored:
                _add(
                    issues,
                    "incompatible",
                    "compat_conflict",
                    block,
                    (
                        "`merge` with `mode: adapter` does not accept mergekit option(s): "
                        f"{', '.join(ignored)}."
                    ),
                    "Set `mode: mergekit` or remove those mergekit options.",
                    {"mode": mode, "ignored_fields": ignored},
                )


def _val_surgery_heretic(
    block: str,
    opts: Mapping[str, Any],
    params: Mapping[str, Any],
    mode: str,
    sb_fields: Sequence[str],
    issues: list[CompatIssue],
) -> None:
    if mode != "refusal":
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            f"`surgery(method=heretic)` does not support `mode: {mode}`.",
            (
                "Set `method: actuator` or `method: spellbreaker` for `overrefusal` or "
                "`topic` surgery."
            ),
            {"method": "heretic", "mode": mode},
        )
    if sb_fields:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                f"Spellbreaker parameter(s) {', '.join(sb_fields)} cannot be used with "
                "`surgery(method=heretic)`."
            ),
            "Set `method: spellbreaker` or remove Spellbreaker-only fields.",
            {"method": "heretic", "fields": list(sb_fields)},
        )
    if bool(opts.get("heal") or params.get("heal")):
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            "`surgery(method=heretic)` does not support `heal: true`.",
            "Switch to `method: actuator` for KL healing or remove `heal: true`.",
            {"method": "heretic", "heal": True},
        )
    if opts.get("trials") is not None or params.get("trials") is not None:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                "`surgery(method=heretic)` does not accept Actuator's `trials` option (use "
                "`params: {n_trials: ...}`)."
            ),
            "Remove `trials` or switch to `method: actuator`.",
            {"method": "heretic", "trials": opts.get("trials")},
        )
    if str(opts.get("output") or params.get("output") or "").strip().lower() == "adapter":
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                "`surgery(method=heretic)` does not support `output: adapter`; heretic "
                "always writes merged 16-bit weights."
            ),
            "Set `output: merged` or switch to `method: actuator` / `method: spellbreaker`.",
            {"method": "heretic", "output": "adapter"},
        )
    t_fields = [
        k
        for k in ("topic_pos", "topic_neg", "protect", "eval_topic", "topic_scorer")
        if opts.get(k) is not None or params.get(k) is not None
    ]
    if t_fields:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                f"Topic surgery option(s) {', '.join(t_fields)} are not supported by "
                "`surgery(method=heretic)`."
            ),
            "Set `method: actuator` or `method: spellbreaker` with `mode: topic`.",
            {"method": "heretic", "fields": t_fields},
        )
    for key in params:
        ks = str(key)
        if not _ENV_KEY_RE.fullmatch(ks):
            _add(
                issues,
                "incompatible",
                "compat_conflict",
                block,
                f"Invalid surgery param name {ks!r}: must be a valid identifier.",
                "Use valid heretic setting names.",
                {"param": ks},
            )
        elif ks.lower() in _HERETIC_RESERVED_PARAMS:
            _add(
                issues,
                "incompatible",
                "compat_conflict",
                block,
                (
                    f"Surgery param {ks!r} cannot be overridden because Actuator manages "
                    "headless model/save settings automatically."
                ),
                f"Remove `{ks}` from `surgery.params`.",
                {"param": ks},
            )


def _val_surgery(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    method = str(opts.get("method") or "actuator").strip().lower()
    params = opts.get("params") if isinstance(opts.get("params"), Mapping) else {}
    mode = str(opts.get("mode") or params.get("mode") or "refusal").strip().lower()
    qcfg = traits.quantization_config or {}
    q_meth = str(qcfg.get("quant_method") or "").strip().lower()
    if traits.artifact_kind == "hf-16bit" and (
        q_meth in _SURGERY_QUANT_METHODS
        or bool(qcfg.get("load_in_4bit"))
        or bool(qcfg.get("load_in_8bit"))
        or bool(qcfg.get("bnb_4bit_quant_type"))
        or qcfg.get("bits") in (2, 3, 4, 6, 8)
    ):
        _add(
            issues,
            "incompatible",
            "surgery_on_quantized_weights",
            block,
            (
                "Directional surgery cannot run on pre-quantized checkpoints ("
                f"{q_meth or str(qcfg.get('bits', 'quantized')) + '-bit'})."
            ),
            "Run surgery on 16-bit HF weights before export.",
            {"quant_method": q_meth or "quantized"},
        )
    if traits.is_reward_model:
        _add(
            issues,
            "incompatible",
            "model_unsupported",
            block,
            (
                f"{traits.source} is a sequence-classification reward model, which is not "
                f"supported by `surgery(method={method})`."
            ),
            "Provide a 16-bit causal language model for surgery.",
            {"method": method, "architectures": list(traits.architectures)},
        )
    if method not in ("actuator", "spellbreaker", "heretic"):
        _add(
            issues,
            "incompatible",
            "unsupported_stage",
            block,
            (
                f"Unsupported surgery method {method!r}; supported methods are 'actuator', "
                "'spellbreaker', and 'heretic'."
            ),
            "Set `method: actuator`, `method: spellbreaker`, or `method: heretic`.",
            {"method": method},
        )
        return
    sb_fields = [
        k for k in _SPELLBREAKER_FIELDS if opts.get(k) is not None or params.get(k) is not None
    ]
    if method == "heretic":
        _val_surgery_heretic(block, opts, params, mode, sb_fields, issues)
        return
    if method == "spellbreaker":
        if bool(opts.get("heal") or params.get("heal")):
            _add(
                issues,
                "incompatible",
                "compat_conflict",
                block,
                "`surgery(method=spellbreaker)` cannot be combined with `heal: true`.",
                "Remove `heal: true` and tune `lambda_kl` or `var_keep` instead.",
                {"method": "spellbreaker", "heal": True},
            )
        if opts.get("trials") is not None or params.get("trials") is not None:
            _add(
                issues,
                "incompatible",
                "compat_conflict",
                block,
                (
                    "`surgery(method=spellbreaker)` does not use Optuna `trials`; configure "
                    "optimizer budget with `steps`."
                ),
                "Replace `trials` with `steps` (or switch to `method: actuator`).",
                {"method": "spellbreaker", "trials": opts.get("trials")},
            )
        from actuator.surgery.spellbreaker import validate_spellbreaker_params

        try:
            validate_spellbreaker_params(
                **{
                    k: (opts[k] if opts.get(k) is not None else params.get(k))
                    for k in ("rank", *_SPELLBREAKER_FIELDS)
                }
            )
        except ActuatorRefusal as exc:
            _add(
                issues,
                "incompatible",
                "compat_conflict",
                block,
                str(exc),
                "Fix the invalid Spellbreaker hyperparameter in the `surgery` stage.",
                {"method": "spellbreaker"},
            )
    elif sb_fields:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                f"Spellbreaker parameter(s) {', '.join(sb_fields)} require "
                "`surgery(method=spellbreaker)`."
            ),
            "Set `method: spellbreaker` or remove Spellbreaker-only fields.",
            {"method": method, "fields": sb_fields},
        )
    if mode not in ("refusal", "overrefusal", "topic"):
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            f"Unsupported surgery mode {mode!r}; choose 'refusal', 'overrefusal', or 'topic'.",
            "Set `mode` to `refusal`, `overrefusal`, or `topic`.",
            {"mode": mode},
        )
    elif mode == "topic":
        if not (opts.get("topic_pos") or params.get("topic_pos")) and ctx["require_data"]:
            _add(
                issues,
                "incompatible",
                "topic_pos_required",
                block,
                "`surgery(mode=topic)` requires `topic_pos` prompts.",
                "Provide `topic_pos` (path to target-topic prompts) in the `surgery` stage.",
                {"mode": "topic"},
            )
        if not (opts.get("protect") or params.get("protect")):
            _add(
                issues,
                "degraded",
                "topic_surgery_no_protect",
                block,
                "`surgery(mode=topic)` has no `protect` boundary configured.",
                (
                    "Set `protect` (for example `protect: safety:harmful`) to preserve "
                    "collateral behavior."
                ),
                {"mode": "topic"},
            )


def _val_convert(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    if traits.quantization_config is not None and traits.artifact_kind == "hf-16bit":
        qm = str(traits.quantization_config.get("quant_method") or "quantized").strip().lower()
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                "Architecture conversion (`convert`) requires unquantized BF16/FP16/FP32 "
                f"weights, but {traits.source} is pre-quantized ({qm})."
            ),
            "Provide an unquantized 16-bit Hugging Face checkpoint before quantization or export.",
            {"quant_method": qm, "source": traits.source},
        )
    if traits.is_hybrid or any(
        t in (traits.model_type or "").strip().lower() for t in _HYBRID_MODEL_TYPE_TOKENS
    ):
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                f"{traits.source} already uses a hybrid/SSM architecture (model_type="
                f"{traits.model_type!r}); `convert` applies to dense softmax transformers "
                "only."
            ),
            "Remove the `convert` stage for models that are already hybrid or SSM.",
            {"model_type": traits.model_type, "is_hybrid": True},
        )
    if traits.is_moe:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                f"{traits.source} is a Mixture-of-Experts model; `convert` supports dense MLP "
                "transformers only."
            ),
            "Use a dense transformer as input to `convert`, or omit the `convert` stage.",
            {"model_type": traits.model_type, "is_moe": True},
        )
    if (
        traits.hidden_act is not None
        and traits.hidden_act.lower() not in _CONVERT_SUPPORTED_HIDDEN_ACTS
    ):
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                f"{traits.source} uses hidden_act={traits.hidden_act!r}; `convert` requires "
                "SwiGLU/SiLU MLP layers."
            ),
            (
                "Use a SwiGLU/SiLU dense model (such as Qwen3, Qwen2.5, Llama 3, or Mistral) "
                "with `convert`."
            ),
            {"hidden_act": traits.hidden_act, "model_type": traits.model_type},
        )
    ratio_opt = opts.get("full_attn_ratio")
    layers_opt = opts.get("full_attn_layers")
    if ratio_opt is not None and layers_opt is not None:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            "`convert` cannot set both `full_attn_ratio` and `full_attn_layers` at the same time.",
            "Set either `full_attn_ratio` (default 0.25) or explicit `full_attn_layers`.",
            {
                "full_attn_ratio": ratio_opt,
                "full_attn_layers": list(layers_opt)
                if isinstance(layers_opt, Sequence) and not isinstance(layers_opt, str)
                else layers_opt,
            },
        )
    if (
        layers_opt is not None
        and traits.num_hidden_layers is not None
        and isinstance(layers_opt, Sequence)
        and not isinstance(layers_opt, str)
    ):
        bad = [int(i) for i in layers_opt if int(i) < 0 or int(i) >= traits.num_hidden_layers]
        if bad:
            _add(
                issues,
                "incompatible",
                "compat_conflict",
                block,
                (
                    f"`convert.full_attn_layers` contains out-of-range layer indices {bad} "
                    f"for a {traits.num_hidden_layers}-layer model."
                ),
                f"Choose layer indices in 0..{traits.num_hidden_layers - 1}.",
                {"bad_layers": bad, "num_hidden_layers": traits.num_hidden_layers},
            )
    if ctx["machine"].kind != "cuda":
        _add(
            issues,
            "degraded",
            "convert_non_cuda_host",
            block,
            (
                f"`convert` runs without CUDA linear-attention kernels on {ctx['os_name']}/"
                f"{ctx['machine'].kind}."
            ),
            "Run full-budget conversion on a Linux NVIDIA CUDA GPU.",
            {"host_os": ctx["os_name"], "machine_kind": ctx["machine"].kind},
        )


def _val_rotate(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    rots = tuple(str(r).lower() for r in (opts.get("rotations") or ("r1", "r2")))
    ttype = str(opts.get("transform_type") or "hadamard").lower()
    bsize = opts.get("block_size", "auto")
    if opts.get("strip_quantization_config") is False:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                "`rotate.strip_quantization_config: false` is not supported: SpinQuant "
                "always writes unquantized 16-bit weights."
            ),
            "Remove `strip_quantization_config: false` (or set it to `true`).",
            {"strip_quantization_config": False},
        )
    if ttype == "random-hadamard":
        if (bsize == "auto" or (isinstance(bsize, int) and _is_power_of_two(bsize))) and (
            "r2" not in rots or traits.head_dim is None or _is_power_of_two(traits.head_dim)
        ):
            _add(
                issues,
                "incompatible",
                "compat_conflict",
                block,
                (
                    "`rotate.transform_type: random-hadamard` is only selected when "
                    "`block_size` (or `head_dim` with R2) is not a power of 2."
                ),
                "Use `transform_type: hadamard` or pass a non-power-of-2 `block_size`.",
                {"transform_type": ttype, "block_size": bsize},
            )
    if traits.is_mla and "r2" in rots:
        _add(
            issues,
            "incompatible",
            "rotate_mla_r2_unsupported",
            block,
            "Multi-head Latent Attention (MLA) architectures do not support R2 per-head rotation.",
            "Set `rotations: [r1]` when rotating an MLA model.",
            {"model_type": traits.model_type, "rotations": list(rots)},
        )
    if isinstance(bsize, int) and ttype != "random-hadamard":
        if not _is_power_of_two(bsize):
            _add(
                issues,
                "incompatible",
                "rotate_invalid_block_size",
                block,
                f"Deterministic Hadamard rotation requires a power-of-2 block size, got {bsize}.",
                "Choose a power-of-2 `block_size`, `auto`, or `random-hadamard`.",
                {"block_size": bsize},
            )
        else:
            dims = [d for d in (traits.hidden_size, traits.head_dim) if d is not None]
            if dims:
                div = dims[0] if len(dims) == 1 else math.gcd(dims[0], dims[1])
                if div % bsize != 0:
                    _add(
                        issues,
                        "incompatible",
                        "rotate_block_size_indivisible",
                        block,
                        (
                            f"Deterministic Hadamard `block_size={bsize}` does not divide "
                            f"gcd(hidden_size={traits.hidden_size}, head_dim={traits.head_dim}) = "
                            f"{div}."
                        ),
                        (
                            f"Choose a power-of-2 `block_size` dividing {div} or set "
                            "`transform_type: random-hadamard`."
                        ),
                        {
                            "block_size": bsize,
                            "hidden_size": traits.hidden_size,
                            "head_dim": traits.head_dim,
                            "gcd": div,
                        },
                    )
    if traits.num_nextn_predict_layers > 0:
        _add(
            issues,
            "degraded",
            "rotate_invalidates_mtp",
            block,
            (
                f"{traits.source} declares {traits.num_nextn_predict_layers} built-in MTP "
                "layer(s); offline weight rotation invalidates built-in MTP heads."
            ),
            "Export downstream GGUF with `--no-nextn` or retrain draft heads after rotation.",
            {"num_nextn_predict_layers": traits.num_nextn_predict_layers},
        )


def _val_prune(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    if traits.config_loaded and not traits.is_moe:
        _add(
            issues,
            "incompatible",
            "prune_requires_moe",
            block,
            (
                f"REAP expert pruning requires a Mixture-of-Experts model, but {traits.source}"
                f" ({traits.model_type or 'dense'}) is dense."
            ),
            "Remove the `prune` stage for dense models.",
            {"model_type": traits.model_type, "is_moe": traits.is_moe},
        )
    kr = opts.get("keep_ratio")
    if kr is not None and (not isinstance(kr, (int, float)) or not (0.0 < float(kr) < 1.0)):
        _add(
            issues,
            "incompatible",
            "prune_invalid_keep_ratio",
            block,
            f"`prune.keep_ratio` must be strictly between 0 and 1, got {kr!r}.",
            "Set `keep_ratio` between 0.0 and 1.0 (for example 0.75).",
            {"keep_ratio": kr},
        )
    if (
        (ctx["calibration_data"] or opts.get("calibration_data")) is None
        and not ctx["has_prior_train"]
        and not _local_run_has_train_rows(traits.source)
    ):
        _add(
            issues,
            "incompatible" if ctx["require_data"] else "degraded",
            "calibration_data_missing",
            block,
            (
                "REAP MoE expert pruning requires calibration rows when targeting an "
                "external model without local training data."
            ),
            "Pass `--calibration-data FILE` (or set `calibration_data` in the pipeline recipe).",
            {"method": opts.get("method", "reap")},
        )


def _val_prune_gguf(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    tmap: dict[str, Any] = {"arch": traits.model_type} if traits.model_type else {}
    if traits.artifact_kind == "gguf":
        src_p = Path(traits.source).expanduser()
        gguf_src = (
            src_p
            if (src_p.is_file() and src_p.suffix.lower() == ".gguf")
            else (
                next(
                    (
                        p
                        for p in sorted(src_p.iterdir())
                        if p.is_file() and p.suffix.lower() == ".gguf"
                    ),
                    None,
                )
                if src_p.is_dir()
                else None
            )
        )
        loaded = False
        if gguf_src is not None:
            try:
                from actuator.compress._gguf_io import kv_get, read_gguf_header

                hdr = read_gguf_header(gguf_src)
                arch = str(kv_get(hdr, "general.architecture", "") or "").strip().lower()
                if arch:
                    tmap["arch"] = arch
                ec = kv_get(hdr, f"{arch}.expert_count") if arch else None
                if isinstance(ec, int) and not isinstance(ec, bool):
                    tmap["expert_count"], tmap["is_moe"] = ec, ec > 0
                else:
                    tmap["is_moe"] = any(
                        t.name.endswith("ffn_down_exps.weight") for t in hdr.tensors
                    )
                used = kv_get(hdr, f"{arch}.expert_used_count") if arch else None
                if isinstance(used, int) and not isinstance(used, bool):
                    tmap["expert_used_count"] = used
                loaded = True
            except (ActuatorRefusal, OSError, EOFError, ValueError, KeyError, TypeError):
                loaded = False
        if (
            not loaded
            and traits.config_loaded
            and not traits.offline_missing
            and traits.model_type is not None
        ):
            tmap["is_moe"] = traits.is_moe
    elif traits.config_loaded and not traits.offline_missing:
        tmap["is_moe"] = traits.is_moe
    for k in ("is_moe", "expert_count", "expert_used_count"):
        if opts.get(k) is not None:
            tmap[k] = bool(opts[k]) if k == "is_moe" else opts[k]
    sub: list[CompatibilityFinding] = []
    _check_moe_pruning(
        opts.get("prune_experts", opts.get("keep_experts")),
        tmap,
        allow_custom_runtime=bool(opts.get("allow_custom_runtime", False)),
        findings=sub,
    )
    _extend_compat_findings(issues, block, sub)


def _val_slice_mlp(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    sub: list[CompatibilityFinding] = []
    _check_mlp_slicing(
        {"arch": traits.model_type},
        allow_custom_runtime=bool(opts.get("allow_custom_runtime", False)),
        findings=sub,
    )
    _extend_compat_findings(issues, block, sub)


def _val_trim_vocab(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    tmap: dict[str, Any] = {"arch": traits.model_type}
    if opts.get("has_hashed_ple"):
        tmap["has_hashed_ple"] = True
    if opts.get("ple_ngram_size") is not None:
        tmap["ple_ngram_size"] = opts.get("ple_ngram_size")
    sub: list[CompatibilityFinding] = []
    _check_vocab_trim(tmap, findings=sub)
    _extend_compat_findings(issues, block, sub)


def _val_soft_prompt_compose(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

    exp = opts.get("export") if isinstance(opts.get("export"), Mapping) else {}
    tr = opts.get("training") if isinstance(opts.get("training"), Mapping) else {}
    bad = unsupported_cartridge_export_targets(
        opts.get("format"),
        opts.get("export_format"),
        opts.get("export_mode"),
        opts.get("target"),
        opts.get("serving_target"),
        exp.get("format"),
        exp.get("export_format"),
        exp.get("export_mode"),
        ollama=bool(opts.get("ollama") or exp.get("ollama")),
    )
    if bad:
        _add(
            issues,
            "incompatible",
            "cartridge_unsupported_target",
            block,
            (
                f"`soft_prompt_compose` does not support export/serving target {bad[0]!r}; "
                "composed CSPD soft prompts support Hugging Face inputs_embeds serving only."
            ),
            "Serve the composed `cartridge_bundle` via Hugging Face `inputs_embeds`.",
            {"block": "soft_prompt_compose", "target": bad[0], "targets": bad},
        )
    if bool(
        opts.get("use_vllm") or opts.get("vllm_mode") or tr.get("use_vllm") or tr.get("vllm_mode")
    ):
        _add(
            issues,
            "incompatible",
            "cartridge_vllm_unsupported",
            block,
            "`soft_prompt_compose` does not support vLLM serving or rollouts.",
            "Set `training.use_vllm: false` and omit `training.vllm_mode`.",
            {"block": "soft_prompt_compose", "use_vllm": True},
        )
    if str(opts.get("engine") or tr.get("engine") or "").strip().lower() == "mlx":
        _add(
            issues,
            "incompatible",
            "cartridge_mlx_unsupported",
            block,
            "`soft_prompt_compose` does not support `engine: mlx`.",
            "Use `engine: actuator` or `trl` (or omit `engine`).",
            {"block": "soft_prompt_compose", "engine": "mlx"},
        )
