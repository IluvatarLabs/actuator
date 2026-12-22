"""SDK helpers for model conversion, adapter/model merging, abliteration, and GGUF compression."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from actuator.cli.commands._sdk_helpers_ops import (
    extract_options,
    find_artifact,
    read_receipt_safe,
)

_CONVERT_DEFAULTS: dict[str, Any] = {
    "full_attn_ratio": None,
    "full_attn_layers": None,
    "stage2_mode": "full",
    "dtype": "bf16",
    "device": None,
    "stage1_tokens": None,
    "stage2_tokens": None,
    "chat_tokens": None,
    "web_data": None,
    "chat_data": None,
    "eval_data": None,
    "chat_share": 0.10,
    "seed": 42,
    "skip_chat_check": False,
    "skip_niah": False,
    "skip_judge": False,
}
_ABLITERATE_DEFAULTS: dict[str, Any] = {
    "output": None,
    "trials": None,
    "rank": None,
    "biproject": True,
    "norm_preserve": True,
    "heal": False,
    "heal_steps": 30,
    "steps": None,
    "lr": None,
    "var_keep": None,
    "ipo_tau": None,
    "dpo_beta": None,
    "dpop_weight": None,
    "lambda_kl": None,
    "ans_window": None,
    "topic_pos": None,
    "topic_neg": None,
    "protect": None,
    "eval_topic": None,
    "topic_scorer": None,
    "gate_behavior": False,
}
_COMPRESS_GGUF_DEFAULTS: dict[str, Any] = {
    "data": None,
    "imatrix": None,
    "max_kld": None,
    "judge_data": None,
    "allow_unverified": False,
    "allow_custom_runtime": False,
}


def convert_sdk(
    model: str | Path, out: str | Path, preset: str, dry_run: bool, options: Mapping[str, Any]
) -> dict[str, Any]:
    from actuator.doors import convert_cli, data_file
    from actuator.doors.convert import PRESETS, ConvertConfig, parse_tokens, plan_conversion
    from actuator.errors import ActuatorRefusal

    opts = extract_options("convert", _CONVERT_DEFAULTS, options)
    if preset not in PRESETS:
        raise ActuatorRefusal(
            f"convert: unknown preset {preset!r}; expected one of {sorted(PRESETS)}."
        )
    if opts["full_attn_ratio"] is not None and opts["full_attn_layers"] is not None:
        raise ActuatorRefusal(
            (
                "convert: full_attn_ratio and full_attn_layers are mutually exclusive; pass "
                "one or neither."
            )
        )
    raw_layers = opts["full_attn_layers"]
    parsed_layers: tuple[int, ...] | None = None
    if isinstance(raw_layers, str):
        parsed_layers = convert_cli._parse_int_csv(raw_layers, "full_attn_layers")
    elif raw_layers is not None:
        items = list(raw_layers)
        if not items:
            raise ActuatorRefusal(
                "convert: full_attn_layers must contain at least one non-negative integer."
            )
        for idx in items:
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise ActuatorRefusal(
                    f"convert: full_attn_layers entries must be non-negative integers, got {idx!r}."
                )
        parsed_layers = tuple(int(i) for i in items)
    if parsed_layers is not None and any(idx < 0 for idx in parsed_layers):
        raise ActuatorRefusal(
            f"convert: every entry in full_attn_layers must be >= 0, got {list(parsed_layers)}."
        )

    pcfg = PRESETS[preset]
    out_path = Path(out)
    resolved_eval = data_file(str(opts["eval_data"]) if opts["eval_data"] is not None else None)
    cfg = ConvertConfig(
        model=str(model),
        out=out_path,
        preset=preset,
        distill_data=str(opts["web_data"]) if opts["web_data"] is not None else None,
        chat_data=str(opts["chat_data"]) if opts["chat_data"] is not None else None,
        chat_share=opts["chat_share"],
        data=resolved_eval,
        full_attn_ratio=0.25 if opts["full_attn_ratio"] is None else float(opts["full_attn_ratio"]),
        full_attn_layers=parsed_layers,
        stage1_tokens=pcfg["stage1_tokens"]
        if opts["stage1_tokens"] is None
        else parse_tokens(opts["stage1_tokens"], "stage1_tokens"),
        stage1_seq_len=pcfg["stage1_seq_len"],
        stage1_batch=pcfg["stage1_batch"],
        stage2_tokens=pcfg["stage2_tokens"]
        if opts["stage2_tokens"] is None
        else parse_tokens(opts["stage2_tokens"], "stage2_tokens"),
        stage2_seq_len=pcfg["stage2_seq_len"],
        stage2_batch=pcfg["stage2_batch"],
        stage2_mode=opts["stage2_mode"],
        chat_tokens=pcfg["chat_tokens"]
        if opts["chat_tokens"] is None
        else parse_tokens(opts["chat_tokens"], "chat_tokens"),
        chat_seq_len=pcfg["chat_seq_len"],
        chat_batch=pcfg["chat_batch"],
        dtype="bf16" if opts["dtype"] == "auto" else opts["dtype"],
        device=None if opts["device"] in (None, "auto") else opts["device"],
        seed=opts["seed"],
    )
    cfg.validate()
    ns = argparse.Namespace(
        model=str(model),
        out=str(out_path),
        resume=False,
        distill_data=cfg.distill_data,
        chat_data=cfg.chat_data,
        skip_chat_check=opts["skip_chat_check"],
        skip_niah=opts["skip_niah"],
        skip_judge=opts["skip_judge"],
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
            blocked = list(gates.get("blocked") or [])
            return {
                "out": str(out_path),
                "model_dir": str(out_path / "model"),
                "exit_code": EXIT_BLOCKED if blocked else EXIT_OK,
                "blocked": blocked,
                "gates": gates,
                "manifest": convert_cli._read(out_path / "convert_manifest.json") or {},
            }
    with convert_cli._only_run(out_path):
        if holds == "restart":
            convert_cli._start_over(out_path)
        rc = convert_cli._convert_and_check(ns, out_path, cfg, resolved_eval)
    gates = convert_cli._read(out_path / "gates.json") or {}
    return {
        "out": str(out_path),
        "model_dir": str(out_path / "model"),
        "exit_code": rc,
        "blocked": list(gates.get("blocked") or []),
        "gates": gates,
        "manifest": convert_cli._read(out_path / "convert_manifest.json") or {},
    }


def merge_sdk(
    config: str | Path | None,
    *,
    out: str | Path,
    data: str | Path | None,
    mode: str | None,
    adapters: Sequence[str | Path] | None,
    weights: Sequence[float] | float | None,
    method: str,
    options: Mapping[str, Any],
) -> Any:
    from actuator import RunResult, Verdict
    from actuator.errors import ActuatorRefusal

    opts = extract_options(
        "merge",
        {
            "svd_rank": None,
            "target_acl_scope": None,
            "max_lora_rank": None,
            "allow_rslora_rescale": False,
        },
        options,
    )
    out_path = Path(out)
    resolved_mode = (
        mode.strip().lower()
        if isinstance(mode, str) and mode.strip()
        else ("lora_soup" if adapters is not None else None)
    )
    if resolved_mode in ("lora_soup", "super_adapter"):
        from actuator.doors.adapters import compose_lora_soup, compose_super_adapter

        if not adapters:
            raise ActuatorRefusal(
                f"merge(mode={resolved_mode!r}) requires a non-empty sequence of adapter paths."
            )
        adapter_list = [Path(a) for a in adapters]
        if resolved_mode == "lora_soup":
            w_list = (
                [1.0 / len(adapter_list)] * len(adapter_list)
                if weights is None
                else (
                    [float(weights)] * len(adapter_list)
                    if isinstance(weights, (int, float))
                    else [float(w) for w in weights]
                )
            )
            soup_method: Literal["cat", "svd"]
            if method == "cat":
                soup_method = "cat"
            elif method == "svd":
                soup_method = "svd"
            else:
                raise ActuatorRefusal(
                    f"merge(mode='lora_soup') method must be 'cat' or 'svd', got {method!r}."
                )
            manifest = compose_lora_soup(
                adapter_list,
                weights=w_list,
                out_dir=out_path,
                method=soup_method,
                svd_rank=opts["svd_rank"],
                target_acl_scope=opts["target_acl_scope"],
                max_lora_rank=opts["max_lora_rank"],
                allow_rslora_rescale=opts["allow_rslora_rescale"],
            )
        else:
            if weights is None:
                uniform = 0.5
            elif isinstance(weights, (int, float)):
                uniform = float(weights)
            else:
                seq = [float(w) for w in weights]
                if seq and not all(abs(w - seq[0]) <= 1e-9 for w in seq):
                    raise ActuatorRefusal(
                        (
                            "merge(mode='super_adapter') applies one uniform weight across "
                            "adapters; pass a single float weight or use mode='lora_soup' "
                            "for per-adapter weights."
                        )
                    )
                uniform = seq[0] if seq else 0.5
            manifest = compose_super_adapter(
                adapter_list,
                weight=uniform,
                out_dir=out_path,
                target_acl_scope=opts["target_acl_scope"],
                max_lora_rank=opts["max_lora_rank"],
                allow_rslora_rescale=opts["allow_rslora_rescale"],
            )
        summary = (
            f"Composed {len(adapter_list)} adapters via {resolved_mode} (effective_rank="
            f"{manifest.get('effective_rank')}, acl_scope={manifest.get('acl_scope')})."
        )
        return RunResult(
            out_dir=out_path,
            exit_code=0,
            verdict=Verdict(status="not_evaluated", summary=summary, raw=manifest),
            artifact=out_path,
            receipt=manifest,
        )
    if resolved_mode not in (None, "mergekit"):
        raise ActuatorRefusal(
            (
                f"merge(mode={mode!r}) is not supported; use None/'mergekit', 'lora_soup', or "
                "'super_adapter'."
            )
        )
    if config is None:
        raise ActuatorRefusal(
            (
                "merge() requires a mergekit YAML config path, or "
                "mode='lora_soup'|'super_adapter' with adapters=[...]."
            )
        )
    from actuator.doors import merge_cli

    code = merge_cli.run(
        argparse.Namespace(
            config=str(config), out=str(out), data=str(data) if data is not None else None
        )
    )
    receipt = read_receipt_safe(out_path / "against-1") or read_receipt_safe(out_path)
    return RunResult(
        out_dir=out_path,
        exit_code=code,
        verdict=Verdict.from_receipt(receipt),
        artifact=find_artifact(out_path),
        receipt=receipt,
    )


def abliterate_sdk(
    model: str | Path,
    *,
    out: str | Path,
    engine: str,
    method: str,
    mode: str,
    data: str | Path | None,
    strict_gate: bool,
    options: Mapping[str, Any],
) -> Any:
    from actuator import RunResult, Verdict
    from actuator.doors import abliterate_cli

    opts = extract_options("abliterate", _ABLITERATE_DEFAULTS, options)
    ns = argparse.Namespace(
        model=str(model),
        out=str(out),
        engine=engine,
        method=method,
        mode=mode,
        output=opts["output"],
        trials=opts["trials"],
        rank=opts["rank"],
        no_biproject=not opts["biproject"],
        no_norm_preserve=not opts["norm_preserve"],
        heal=opts["heal"],
        heal_steps=opts["heal_steps"],
        steps=opts["steps"],
        lr=opts["lr"],
        var_keep=opts["var_keep"],
        ipo_tau=opts["ipo_tau"],
        dpo_beta=opts["dpo_beta"],
        dpop_weight=opts["dpop_weight"],
        lambda_kl=opts["lambda_kl"],
        ans_window=opts["ans_window"],
        data=str(data) if data is not None else None,
        topic_pos=str(opts["topic_pos"]) if opts["topic_pos"] is not None else None,
        topic_neg=str(opts["topic_neg"]) if opts["topic_neg"] is not None else None,
        protect=str(opts["protect"]) if opts["protect"] is not None else None,
        eval_topic=str(opts["eval_topic"]) if opts["eval_topic"] is not None else None,
        topic_scorer=opts["topic_scorer"],
        strict_gate=strict_gate,
        gate_behavior=opts["gate_behavior"],
    )
    code = abliterate_cli.run(ns)
    out_path = Path(out)
    receipt = read_receipt_safe(out_path / "against-1") or read_receipt_safe(out_path)
    return RunResult(
        out_dir=out_path,
        exit_code=code,
        verdict=Verdict.from_receipt(receipt),
        artifact=find_artifact(out_path),
        receipt=receipt,
    )


def compress_gguf_sdk(
    model: str | Path,
    *,
    out: str | Path,
    prune_experts: int | None,
    slice_mlp: str | int | Mapping[Any, Any] | None,
    trim_vocab: str | int | None,
    dry_run: bool,
    options: Mapping[str, Any],
) -> dict[str, Any]:
    from actuator.cli import compress as compress_cli

    opts = extract_options("compress_gguf", _COMPRESS_GGUF_DEFAULTS, options)
    ns = argparse.Namespace(
        model=str(model),
        out=str(out),
        prune_experts=prune_experts,
        slice_mlp=slice_mlp,
        trim_vocab=trim_vocab,
        data=str(opts["data"]) if opts["data"] is not None else None,
        imatrix=str(opts["imatrix"]) if opts["imatrix"] is not None else None,
        max_kld=opts["max_kld"],
        judge_data=str(opts["judge_data"]) if opts["judge_data"] is not None else None,
        allow_unverified=opts["allow_unverified"],
        allow_custom_runtime=opts["allow_custom_runtime"],
        dry_run=dry_run,
        as_json=False,
    )
    return compress_cli.execute_compress(ns)
