# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Train preview, compatibility merging/sanitization, and agent preview synthesis helpers."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shlex
import sys
import tempfile
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, plain_error, refusal_record
from actuator.server.jobs import COMMANDS, is_frozen_harness_opt, job_request, parse_argv
from actuator.server.routes import host_for_machine

logger = logging.getLogger(__name__)
_RAW_COMPAT_NOTE = re.compile(r"^\[(?:DEGRADED|ORDERED|INCOMPATIBLE)\]\s*\([a-z0-9_]+\)")


def _merge_compat_reports(
    check_r: dict[str, Any] | None, recipe_r: dict[str, Any] | None
) -> dict[str, Any] | None:
    if check_r is None:
        return recipe_r
    if recipe_r is None:
        return check_r
    seen: set[tuple[str, str]] = set()
    findings: list[dict[str, Any]] = []
    for src in (check_r, recipe_r):
        for raw in src.get("findings") or ():
            if not isinstance(raw, dict):
                continue
            item = dict(raw)
            lvl = item.get("level") or item.get("state")
            if isinstance(lvl, str):
                item.setdefault("level", lvl)
                item.setdefault("state", lvl)
            key = (str(item.get("code") or ""), str(item.get("message") or ""))
            if key not in seen:
                seen.add(key)
                findings.append(item)
    counts = {
        k: sum(1 for i in findings if str(i.get("level") or i.get("state") or "") == k)
        for k in ("incompatible", "ordered", "degraded", "compatible")
    }
    state = (
        "incompatible"
        if counts["incompatible"]
        else (
            "ordered"
            if counts["ordered"]
            else ("degraded" if counts["degraded"] else str(recipe_r.get("state") or "compatible"))
        )
    )
    return {
        "ok": bool(check_r.get("ok", True)) and bool(recipe_r.get("ok", True)),
        "state": state,
        "counts": counts,
        "findings": findings,
        "blocking": [i for i in findings if i.get("blocking") or i.get("level") == "incompatible"],
        "warnings": [
            i
            for i in findings
            if not i.get("blocking") and i.get("level") in ("degraded", "ordered")
        ],
        **(
            {"canonical_order": recipe_r["canonical_order"]}
            if "canonical_order" in recipe_r
            else {}
        ),
    }


def _preview_hub_models(body: dict[str, Any]) -> list[str]:
    ov = body.get("overrides") if isinstance(body.get("overrides"), dict) else {}
    found: list[str] = []
    for item in (
        body.get("model"),
        ov.get("model"),
        body.get("teacher"),
        ov.get("transform.teacher_model"),
        body.get("tokenizer"),
        ov.get("tokenizer"),
    ):
        if not isinstance(item, str):
            continue
        s = item.strip()
        if not s:
            continue
        p = Path(s).expanduser()
        if (
            s not in found
            and not p.is_dir()
            and not p.is_file()
            and not s.lower().endswith(".gguf")
        ):
            found.append(s)
    return found


def preview_compatibility(
    body: dict[str, Any], recipe_yaml: str | None = None
) -> dict[str, Any] | None:
    import yaml

    from actuator.harness.contracts import container_runs_refusal
    from actuator.recipes import compat, hardware
    from actuator.recipes.stages import is_pipeline_document, runs_agent_tasks
    from actuator.server.readiness import normalize_steps_enabled, request_needs

    parsed: dict[str, Any] | None = None
    if isinstance(recipe_yaml, str) and recipe_yaml.strip():
        with suppress(yaml.YAMLError):
            loaded = yaml.safe_load(recipe_yaml)
            if isinstance(loaded, dict):
                parsed = normalize_steps_enabled(loaded) if is_pipeline_document(loaded) else loaded
    if container_runs_refusal() is not None and (
        request_needs(body) is not None or (parsed is not None and runs_agent_tasks(parsed))
    ):
        return None

    ov = body.get("overrides") if isinstance(body.get("overrides"), dict) else {}
    model = body.get("model") or ov.get("model") or (parsed or {}).get("model")
    harness = body.get("harness") or ov.get("harness")
    coopt = body.get("coopt")
    hopt = body.get("harness_opt")
    guard = bool(body.get("guard"))
    refl_m = body.get("reflection_model") or ov.get("reflection_model")
    refl_b = (
        body.get("reflection_api_base")
        or ov.get("reflection_api_base")
        or body.get("reflection_base_url")
        or ov.get("reflection_base_url")
    )
    refl_extra = {
        **(
            {"reflection_model": refl_m.strip()}
            if isinstance(refl_m, str) and refl_m.strip()
            else {}
        ),
        **(
            {"reflection_api_base": refl_b.strip()}
            if isinstance(refl_b, str) and refl_b.strip()
            else {}
        ),
        **({"harness": harness} if harness else {}),
    }

    if parsed is not None and is_pipeline_document(parsed):
        target = parsed
    elif coopt == "alternating":
        step: dict[str, Any] = {
            "id": "coopt",
            "kind": "coopt",
            "config": {
                "schedule": "alternating",
                "harness_engine": hopt or "gepa",
                "guard": guard,
                "semantic_floor": True,
                **refl_extra,
            },
        }
        if parsed is not None:
            step["recipe"] = parsed
        target = {
            **({"model": model} if model else {}),
            **({"harness": harness} if harness else {}),
            "steps": [step],
        }
    elif hopt in ("gepa", "skillopt") and coopt in (None, "off"):
        target = {
            **({"model": model} if model else {}),
            **({"harness": harness} if harness else {}),
            "steps": [
                {
                    "id": "refine_harness",
                    "kind": "harness_refine",
                    "config": {
                        "engine": hopt,
                        "weights_frozen": True,
                        "guard": guard,
                        "semantic_floor": True,
                        **refl_extra,
                    },
                }
            ],
        }
    elif parsed is not None:
        target = dict(parsed)
        if harness:
            target["transform"] = {
                **(target.get("transform") or {}),
                "harness": (target.get("transform") or {}).get("harness", harness),
            }
            target.setdefault("harness", harness)
    else:
        goal = body.get("goal")
        src_spec = body.get("source_hub") or body.get("source_path")
        kind = (
            "harness_adapter"
            if harness and goal in (None, "auto", "grpo")
            else (str(goal) if isinstance(goal, str) and goal != "auto" else "sft")
        )
        tf: dict[str, Any] = {"kind": kind, **({"harness": harness} if harness else {})}
        if isinstance(src_spec, str) and src_spec.startswith(("harbor:", "env:", "vf:")):
            tf["environment"] = src_spec
        quant = body.get("quant") or ov.get("quantization")
        target = {
            **({"model": model} if model else {}),
            **({"harness": harness} if harness else {}),
            **({"quantization": quant} if quant else {}),
            "transform": tf,
            **({"training": {"engine": body["engine"]}} if body.get("engine") else {}),
        }
    try:
        return compat.check_compatibility(target, hardware=hardware.detect()).to_dict()
    except Exception as exc:
        logger.debug("preview_compatibility skipped on partial draft: %s", exc)
        return None


def _shown_compatibility(recipe: Any, *, processes: int | None = None) -> dict[str, Any]:
    from actuator.recipes import pipeline
    from actuator.recipes.compat import check_recipe_compatibility

    report = check_recipe_compatibility(
        recipe, context=pipeline.compat_context_for(recipe, processes=processes)
    )
    vis = getattr(report, "visible", None)
    findings = list(
        vis()
        if callable(vis)
        else (vis or [f for f in report.findings if f.state in ("incompatible", "degraded")])
    )
    return {"findings": [f.to_dict() for f in findings if not f.blocks_run]}


def _empty_preview(
    command: str,
    *,
    refused: dict[str, Any] | None = None,
    compatibility: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "recipe": None,
        "settings": None,
        "split": None,
        "command": command,
        "out": None,
        "estimate": None,
        "refused": refused,
        "plan": None,
        "compatibility": compatibility,
    }


def _synthesize_agent_recipe(body: Mapping[str, Any], display_source: str) -> str | None:
    from actuator.server.readiness import request_needs

    if request_needs(body) is None:
        return None
    from actuator.recipes.train import _synthesize_harness_pipeline, render_recipe

    harness = str(body.get("harness") or "pi").strip() or "pi"
    coopt = str(body.get("coopt") or "off").strip().lower()
    coopt = coopt if coopt in ("off", "alternating") else "off"
    hopt = body.get("harness_opt") if body.get("harness_opt") in ("gepa", "skillopt") else None
    ov = body.get("overrides") if isinstance(body.get("overrides"), Mapping) else {}
    ds = str(body.get("source_hub") or display_source or "").strip()
    if not ds:
        return None
    int_opt = lambda val, default: (
        int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else default
    )
    lora_r = int_opt(body.get("lora_r"), 16)
    base_doc: dict[str, Any] = {
        "run": {
            "id": "preview",
            "seed": body["seed"]
            if isinstance(body.get("seed"), int) and not isinstance(body.get("seed"), bool)
            else 42,
        },
        "model": str(body.get("model") or ov.get("model") or "Qwen/Qwen3-4B").strip()
        or "Qwen/Qwen3-4B",
        "quantization": str(
            body.get("quant") or body.get("quantization") or ov.get("quantization") or "nf4"
        ).strip(),
        "lora": {
            "r": lora_r,
            "alpha": int_opt(body.get("lora_alpha"), lora_r),
            "dropout": 0.0,
            "targets": "all-linear",
        },
        "transform": {"kind": "grpo", "environment": ds, "harness": harness},
        "budget": {"steps": int_opt(body.get("steps") or ov.get("budget.steps"), 100)},
        "training": {
            "engine": str(body.get("engine") or ov.get("training.engine") or "actuator").strip()
        },
    }
    try:
        pdoc, pcom = _synthesize_harness_pipeline(
            base_doc,
            dataset_spec=ds,
            harness=harness,
            coopt=coopt,
            harness_opt=hopt,
            guard=bool(body.get("guard")),
            efficiency_shaping=bool(body.get("efficiency_shaping")),
            reflection_model=body["reflection_model"].strip()
            if isinstance(body.get("reflection_model"), str) and body["reflection_model"].strip()
            else None,
            reflection_api_base=body["reflection_api_base"].strip()
            if isinstance(body.get("reflection_api_base"), str)
            and body["reflection_api_base"].strip()
            else None,
            out=Path("runs")
            / f"{coopt if coopt == 'alternating' else (hopt or 'harness')}-{harness}",
        )
        return render_recipe(pdoc, pcom, path=Path("recipe.yaml"), written=False, split=False)
    except Exception as exc:
        logger.debug("agent preview synthesis skipped: %s", exc)
        return None


def _normalize_preview_plan(plan: Any) -> dict[str, Any] | None:
    if not isinstance(plan, dict):
        return None
    norm = dict(plan)
    if isinstance(norm.get("steps"), list):
        norm.setdefault("pipeline_steps", [str(s) for s in norm["steps"] if isinstance(s, str)])
        norm["steps"] = None
    elif norm.get("steps") is not None and (
        isinstance(norm["steps"], bool) or not isinstance(norm["steps"], int)
    ):
        norm["steps"] = None
    if isinstance(norm.get("pipeline_steps"), list):
        norm["pipeline_steps"] = [str(s) for s in norm["pipeline_steps"] if isinstance(s, str)]
    else:
        norm.pop("pipeline_steps", None)
    if isinstance(norm.get("notes"), list):
        norm["notes"] = [
            n for n in norm["notes"] if isinstance(n, str) and not _RAW_COMPAT_NOTE.match(n.strip())
        ]
    return norm


def _apply_train_preview_compat(body: dict[str, Any], preview: dict[str, Any]) -> None:
    from actuator.recipes import compat, hardware
    from actuator.recipes.schema import is_gguf_source

    ov = body.get("overrides") if isinstance(body.get("overrides"), dict) else {}
    pick = lambda *vals: next((v for v in vals if v is not None), None)
    opts: dict[str, Any] = {
        "quantization": pick(body.get("quant"), body.get("quantization"), ov.get("quantization")),
        "qat_scheme": pick(body.get("qat_scheme"), ov.get("training.qat_scheme")),
        "qat_warmup_steps": pick(body.get("qat_warmup_steps"), ov.get("training.qat_warmup_steps")),
        "fp8_training": pick(body.get("fp8_training"), ov.get("training.fp8_training")),
        "engine": pick(body.get("engine"), ov.get("training.engine")),
        "offload_layers": pick(body.get("offload_layers"), ov.get("training.offload_layers")),
        "engram_offload": pick(body.get("engram_offload"), ov.get("training.engram_offload")),
        "gguf_packed": pick(body.get("gguf_packed"), ov.get("training.gguf_packed")),
        "export_mode": pick(body.get("export"), ov.get("export_mode")),
        "gradient_checkpointing": pick(
            body.get("gradient_checkpointing"), ov.get("training.gradient_checkpointing")
        ),
        "lora": body.get("full_finetuning") is not True,
        "gpus": body.get("gpus"),
        "fsdp_offload": body.get("fsdp_offload"),
    }
    model_opt = pick(body.get("model"), ov.get("model"))
    gguf_file = pick(body.get("gguf_file"), ov.get("gguf_file"))
    if isinstance(preview.get("recipe"), str):
        import yaml

        with suppress(yaml.YAMLError):
            c = yaml.safe_load(preview["recipe"])
            if isinstance(c, dict):
                opts["quantization"] = opts["quantization"] or c.get("quantization")
                gguf_file = gguf_file or c.get("gguf_file")
                opts["export_mode"] = opts["export_mode"] or c.get("export_mode")
                if "lora" in c:
                    opts["lora"] = c.get("lora") is not None
                tb = c.get("training") if isinstance(c.get("training"), dict) else {}
                for k in (
                    "qat_scheme",
                    "qat_warmup_steps",
                    "fp8_training",
                    "engine",
                    "gguf_packed",
                    "offload_layers",
                    "engram_offload",
                    "gradient_checkpointing",
                ):
                    if opts[k] is None:
                        opts[k] = tb.get(k)
                model_opt = model_opt or c.get("model")

    is_gguf = is_gguf_source(
        str(model_opt) if isinstance(model_opt, str) else None,
        str(gguf_file) if isinstance(gguf_file, str) else None,
    )
    if not is_gguf and all(
        opts[k] is None
        for k in (
            "quantization",
            "qat_scheme",
            "qat_warmup_steps",
            "fp8_training",
            "offload_layers",
            "engram_offload",
            "gguf_packed",
        )
    ):
        return
    gf_str = gguf_file.strip() if isinstance(gguf_file, str) and gguf_file.strip() else None
    traits = (
        compat.inspect_model_traits(str(model_opt), allow_hub=False, gguf_file=gf_str)
        if isinstance(model_opt, str) and model_opt.strip()
        else compat.ModelTraits(source="<preview>", artifact_kind="gguf" if is_gguf else "hf-16bit")
    )
    machine = hardware.detect()
    hos, harch = host_for_machine(machine)
    report = compat.validate_block(
        "train",
        traits,
        options={k: v for k, v in opts.items() if v is not None},
        machine=machine,
        host_os=hos,
        host_arch=harch,
    )
    preview["compat"] = report.as_dict()
    if not report.ok:
        ex = preview.get("refused")
        if ex is None or (isinstance(ex, dict) and ex.get("code") == "refused"):
            try:
                report.raise_if_incompatible()
            except ActuatorRefusal as exc:
                preview["refused"] = refusal_record(exc)
    elif report.issues and isinstance(preview.get("plan"), dict):
        notes = list(preview["plan"].get("notes") or [])
        notes.extend(
            i.message
            for i in report.issues
            if i.state in ("degraded", "ordered") and i.message not in notes
        )
        preview["plan"] = {**preview["plan"], "notes": notes}


def sanitize_preview_source_text(
    value: str, *, source: str, folder: Path, display_source: str
) -> str:
    """Replace temporary preview paths with ``display_source`` without leaving symlink prefixes."""
    cleaned = value
    for raw_src in sorted(
        dict.fromkeys((str(Path(source).resolve()), str(Path(source)))), key=len, reverse=True
    ):
        if raw_src:
            cleaned = cleaned.replace(raw_src, display_source)
    for root_dir in sorted(
        dict.fromkeys((str(folder.resolve()), str(folder))), key=len, reverse=True
    ):
        if root_dir:
            cleaned = cleaned.replace(root_dir + os.sep, "").replace(root_dir, display_source)
    return cleaned


def _sanitize_preview_refusal(
    refused: dict[str, Any], *, source: str, folder: Path, display_source: str
) -> dict[str, Any]:
    cleaned = dict(refused)
    for f in ("message", "plain"):
        if isinstance(cleaned.get(f), str):
            cleaned[f] = sanitize_preview_source_text(
                cleaned[f], source=source, folder=folder, display_source=display_source
            )
    if isinstance(cleaned.get("facts"), dict):
        cleaned["facts"] = {
            k: (
                sanitize_preview_source_text(
                    v, source=source, folder=folder, display_source=display_source
                )
                if isinstance(v, str)
                else v
            )
            for k, v in cleaned["facts"].items()
        }
    return cleaned


def _preview_prepare(body: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    from actuator import engine
    from actuator.harness.contracts import container_runs_refusal
    from actuator.recipes.stages import AGENT_TASKS_PLATFORM_CODE
    from actuator.server.readiness import request_needs

    with tempfile.TemporaryDirectory(prefix="actuator-preview-check-") as tmp:
        folder = Path(tmp)
        source, text, flags = job_request("train", body, folder)
        assert source is not None
        display = (body.get("source_name") or Path(source).name) if text is not None else source
        cmd = " ".join(shlex.quote(t) for t in ["actuator", "train", display, *flags])
        parse_argv(
            [
                *COMMANDS["train"],
                source,
                *flags,
                "--dry-run",
                "--json",
                "--out",
                str(folder / "out"),
            ]
        )
        is_agent = request_needs(body) is not None
        plat = container_runs_refusal()
        if plat is not None and is_agent:
            early = _empty_preview(
                cmd,
                refused=refusal_record(
                    ActuatorRefusal(f"{plat} Nothing was written.", code=AGENT_TASKS_PLATFORM_CODE)
                ),
            )
            early["recipe"] = _synthesize_agent_recipe(body, display)
            return cmd, early
        if not is_frozen_harness_opt(body):
            typed = (body.get("overrides") or {}).get("training.engine")
            named = body.get("engine") or (typed if isinstance(typed, str) else None)
            missing = engine.unavailable(named)
            if missing is not None:
                early = _empty_preview(
                    cmd, refused=refusal_record(missing), compatibility=preview_compatibility(body)
                )
                early["plan"] = {
                    "engine": named,
                    "engine_installed": False,
                    "steps": None,
                    "quant_4bit": None,
                    "notes": [],
                }
                if is_agent:
                    early["recipe"] = _synthesize_agent_recipe(body, display)
                return cmd, early
        probe = _empty_preview(cmd, compatibility=preview_compatibility(body))
        _apply_train_preview_compat(body, probe)
        if probe.get("refused") is not None:
            if is_agent and probe.get("recipe") is None:
                probe["recipe"] = _synthesize_agent_recipe(body, display)
            return cmd, probe
        return cmd, None


def _clean_preview_yaml(recipe_yaml: str, folder: Path, display: str) -> str:
    for r in dict.fromkeys((folder.resolve(), folder)):
        recipe_yaml = recipe_yaml.replace(str(r / "out" / "data" / "train.jsonl"), display).replace(
            str(r) + os.sep, ""
        )
    return recipe_yaml


def _attach_single_recipe_compat(preview: dict[str, Any]) -> dict[str, Any] | None:
    import yaml

    from actuator.recipes import compat, hardware, memory
    from actuator.recipes.stages import is_pipeline_document

    if not isinstance(preview.get("recipe"), str):
        return None
    try:
        pdoc = yaml.safe_load(preview["recipe"])
    except yaml.YAMLError:
        return None
    if not isinstance(pdoc, dict) or is_pipeline_document(pdoc):
        return None
    if isinstance(preview.get("estimate"), dict):
        with suppress(Exception):
            _, est, _ = memory._estimated(pdoc)
            preview["estimate"].update(
                host_ram_bytes=int(est.host_ram_bytes),
                ssd_mmap_bytes=int(est.ssd_mmap_bytes),
                resident_layers=int(est.resident_layers),
                offloaded_layers=int(est.offloaded_layers),
            )
    val_rc = getattr(compat, "validate_recipe_compatibility", None)
    if not callable(val_rc):
        return None
    allow_custom = bool(
        (pdoc.get("export") or {}).get("allow_custom_runtime", False)
        if isinstance(pdoc.get("export"), dict)
        else False
    )
    cr = val_rc(pdoc, host_kind=hardware.detect().kind, allow_custom_runtime=allow_custom)
    said = {f.message for f in cr.findings}
    if isinstance(preview.get("plan"), dict) and isinstance(preview["plan"].get("notes"), list):
        preview["plan"]["notes"] = [n for n in preview["plan"]["notes"] if n not in said]
    if cr.blocking and preview["refused"] is None:
        try:
            cr.raise_if_blocked()
        except ActuatorRefusal as exc:
            preview["refused"] = refusal_record(exc)
    return cr.as_dict()


def _train_preview_in_process(body: dict[str, Any]) -> dict[str, Any]:
    import yaml

    from actuator import engine
    from actuator.cli import _main as cli_main
    from actuator.recipes.schema import parse_recipe
    from actuator.server.readiness import request_needs

    with tempfile.TemporaryDirectory(prefix="actuator-preview-") as tmp:
        folder = Path(tmp)
        source, text, flags = job_request("train", body, folder)
        assert source is not None
        if text is not None:
            Path(source).write_text(text, encoding="utf-8")
        display = (body.get("source_name") or Path(source).name) if text is not None else source
        cmd = " ".join(shlex.quote(t) for t in ["actuator", "train", display, *flags])
        preview = _empty_preview(cmd)
        parsed_args = parse_argv(
            [
                *COMMANDS["train"],
                source,
                *flags,
                "--dry-run",
                "--json",
                "--out",
                str(folder / "out"),
            ]
        )
        named = None
        missing = None
        if not is_frozen_harness_opt(body):
            typed = (body.get("overrides") or {}).get("training.engine")
            named = body.get("engine") or (typed if isinstance(typed, str) else None)
            missing = engine.unavailable(named)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                cli_main._train(parsed_args, preview)
        except ActuatorRefusal as exc:
            preview["refused"] = refusal_record(exc)
            if exc.code == "engine_missing":
                preview["plan"] = {
                    "engine": exc.facts.get("engine"),
                    "engine_installed": False,
                    "steps": None,
                    "quant_4bit": None,
                    "notes": [],
                }
        except Exception as exc:
            if plain_error(exc) is None:
                raise
            preview["refused"] = refusal_record(exc)

        plan = _normalize_preview_plan(preview.get("plan"))
        if plan is not None:
            plan.pop("compatibility", None)
            preview["plan"] = plan
        gpus = body.get("gpus") if isinstance(body.get("gpus"), int) else None
        shown_c = None
        if isinstance(preview.get("recipe"), str) and preview["recipe"].strip():
            with suppress(Exception):
                shown_c = _shown_compatibility(
                    parse_recipe(
                        yaml.safe_load(preview["recipe"]), source="<preview>", processes=gpus
                    ),
                    processes=gpus,
                )
        is_agent = request_needs(body) is not None
        if isinstance(preview.get("recipe"), str):
            preview["recipe"] = _clean_preview_yaml(preview["recipe"], folder, display)
        if is_agent and preview.get("recipe") is None:
            preview["recipe"] = _synthesize_agent_recipe(body, display)

        if missing is not None:
            ref = preview["refused"]
            if ref is None or ref.get("code") == "engine_missing":
                ref = refusal_record(missing)
            elif text is not None and isinstance(ref, dict):
                ref = _sanitize_preview_refusal(
                    ref, source=source, folder=folder, display_source=display
                )
            preview.update(
                recipe=preview.get("recipe") if is_agent else None,
                settings=None,
                estimate=None,
                refused=ref,
                plan={
                    "engine": named,
                    "engine_installed": False,
                    "steps": None,
                    "quant_4bit": None,
                    "notes": [],
                },
                command=cmd,
                compatibility=_merge_compat_reports(preview_compatibility(body), shown_c),
                out=None,
            )
            return preview

        if plan and plan.get("engine_installed") is False and preview["refused"] is None:
            which = plan["engine"]
            miss = (
                engine.refusal(None) if which == "trl" else engine.unavailable(which)
            ) or engine.refusal(which)
            preview["refused"] = refusal_record(miss)

        _apply_train_preview_compat(body, preview)
        if text is not None and isinstance(preview.get("refused"), dict):
            preview["refused"] = _sanitize_preview_refusal(
                preview["refused"], source=source, folder=folder, display_source=display
            )
        if isinstance(preview.get("recipe"), str):
            preview["recipe"] = _clean_preview_yaml(preview["recipe"], folder, display)

        rc_dict = _attach_single_recipe_compat(preview)
        merged_c = _merge_compat_reports(
            preview_compatibility(body, preview.get("recipe")), rc_dict
        )
        if shown_c and shown_c.get("findings"):
            if merged_c is None:
                merged_c = shown_c
            else:
                seen_m = {
                    str(i.get("message") or "")
                    for i in merged_c.get("findings", ())
                    if isinstance(i, dict)
                }
                extra = [
                    i
                    for i in shown_c["findings"]
                    if isinstance(i, dict) and str(i.get("message") or "") not in seen_m
                ]
                merged_c = {**merged_c, "findings": [*merged_c.get("findings", ()), *extra]}
        preview.update(compatibility=merged_c, command=cmd, out=None)
        return preview
