# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Job request validation, engine/add-on preflight refusals, and recipe/pipeline guards."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path, PureWindowsPath
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes import named
from actuator.server.jobs._options import (
    FOLDER_SOURCES,
    ROWS_KINDS,
    SOURCE_KEYS,
    _generation_spec,
    _train_options,
    export_form,
    is_frozen_harness_opt,
    option_argv,
    train_suffix,
)
from actuator.server.jobs._request_guards import (
    _CONVERT_CHECK_WORDS as _CONVERT_CHECK_WORDS,
    _VLLM_FORMATS as _VLLM_FORMATS,
    _abliterate_requires_expert_unlock as _abliterate_requires_expert_unlock,
    _convert_export_refusal as _convert_export_refusal,
    _convert_folder_for as _convert_folder_for,
    _doc_requests_vocab_trim as _doc_requests_vocab_trim,
    _enforce_vocab_trim_allowed as _enforce_vocab_trim_allowed,
    _eora_ready_here as _eora_ready_here,
    _eval_checks_vllm as _eval_checks_vllm,
    _is_trim_vocab_enabled as _is_trim_vocab_enabled,
    _parse_recipe_doc,
    _pipeline_checks_vllm as _pipeline_checks_vllm,
    _pipeline_entries as _pipeline_entries,
    _pipeline_kept_model as _pipeline_kept_model,
    _pipeline_llmcompressor_requirement,
    _pipeline_needs_llmcompressor as _pipeline_needs_llmcompressor,
    _pipeline_uses_abliteration as _pipeline_uses_abliteration,
    _pipeline_vllm_eval_info as _pipeline_vllm_eval_info,
    _pipeline_vllm_needs_fp8_kv as _pipeline_vllm_needs_fp8_kv,
    _recipe_doc as _recipe_doc,
    _search_requests_vocab_trim as _search_requests_vocab_trim,
    _yaml_file_requests_vocab_trim as _yaml_file_requests_vocab_trim,
    refuse_missing_llmcompressor,
    refuse_unchecked_vllm as refuse_unchecked_vllm,
)


def _validate_gguf_file_arg(raw: Any, *, field: str = "gguf_file") -> str:
    """Validate a GGUF filename or relative shard path inside a Hub GGUF repository."""
    if not isinstance(raw, str):
        raise ActuatorRefusal(f"{field} must be a .gguf filename or relative shard path")
    cleaned = raw.strip()
    if (
        not cleaned
        or any(c in cleaned for c in ("\x00", "\n", "\r"))
        or cleaned.startswith(("/", "\\", "~"))
        or Path(cleaned).is_absolute()
        or bool(PureWindowsPath(cleaned).drive)
        or ".." in cleaned.replace("\\", "/").split("/")
        or not cleaned.lower().endswith(".gguf")
    ):
        raise ActuatorRefusal(f"{field} {raw!r} is not a valid .gguf filename")
    return cleaned


def _validate_local_gguf_file(raw: Any, *, field: str = "base_gguf") -> str:
    """Validate a real local ``.gguf`` file path (refusing Hub IDs, dirs, and spoofed symlinks)."""
    if not isinstance(raw, str):
        raise ActuatorRefusal(f"{field} {raw!r} is not a valid .gguf file path")
    cleaned = raw.strip()
    if not cleaned or "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
        raise ActuatorRefusal(f"{field} {raw!r} is not a valid .gguf file path")
    candidate = Path(cleaned).expanduser()
    if not candidate.is_file():
        raise ActuatorRefusal(f"{field} {raw!r} is not a local .gguf file this server can read")
    resolved = candidate.resolve()
    if candidate.suffix.lower() != ".gguf" or resolved.suffix.lower() != ".gguf":
        raise ActuatorRefusal(f"{field} {raw!r} is not a local .gguf file this server can read")
    return str(resolved)


def _validate_model_source(
    kind: str, source_key: str, raw: str, *, gguf_file: str | None = None
) -> str:
    """Validate and resolve a model/artifact source according to ``kind`` rules."""
    from actuator.actuators import quantize

    file_or_dir_hub = ("eval", "train")
    dir_or_hub = ("export", "compress-rotate", "compress-prune", "compress-recover")
    cleaned = raw.strip()
    if not cleaned or "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
        raise ActuatorRefusal(f"{source_key} {raw!r} is not a valid path or identifier")
    if gguf_file is not None:
        _validate_gguf_file_arg(gguf_file, field="gguf_file")
    candidate = Path(cleaned).expanduser()
    if candidate.is_dir():
        return str(candidate.resolve())
    if kind in file_or_dir_hub and candidate.is_file():
        resolved = candidate.resolve()
        if candidate.suffix.lower() == ".gguf" and resolved.suffix.lower() == ".gguf":
            return str(resolved)
        raise ActuatorRefusal(
            (
                f"{source_key} {raw!r} is not a model directory, .gguf file, or Hugging Face "
                "Hub ID this server can read"
            )
        )
    if (
        kind in (*file_or_dir_hub, *dir_or_hub)
        and ".." not in cleaned.split("/")
        and quantize.is_hub_repo_id(cleaned)
    ):
        return cleaned
    if kind in file_or_dir_hub:
        raise ActuatorRefusal(
            (
                f"{source_key} {raw!r} is not a model directory, .gguf file, or Hugging Face "
                "Hub ID this server can read"
            )
        )
    if kind in dir_or_hub:
        raise ActuatorRefusal(
            f"{source_key} {raw!r} is not a directory or Hugging Face Hub ID this server can read"
        )
    raise ActuatorRefusal(f"{source_key} {raw!r} is not a directory this server can read")


def _validate_pipeline_recipe_source(raw: Any) -> str:
    if not raw or not isinstance(raw, str):
        raise ActuatorRefusal("give recipe, a pipeline YAML path or catalog recipe id")
    cleaned = raw.strip()
    if not cleaned or "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
        raise ActuatorRefusal(f"recipe {raw!r} is not a valid path or catalog recipe id")
    candidate = Path(cleaned).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    if not cleaned.startswith(("/", "./", "../", "~", "\\")) and ".." not in cleaned.split("/"):
        from actuator.recipes.catalog import fetch_catalog

        with suppress(ActuatorRefusal):
            return str(fetch_catalog(cleaned).resolve())
    raise ActuatorRefusal(f"recipe {raw!r} is not a readable YAML file or catalog recipe id")


def _resolve_corpus_build_source(body: dict[str, Any], folder: Path) -> tuple[str, str]:
    from actuator.server.corpus import validate_concept_spec_yaml

    raw_spec = body.get("spec_yaml")
    raw_text = body.get("source_text")
    raw_path = body.get("source_path")
    if raw_spec is not None and raw_text is not None:
        raise ActuatorRefusal("give spec_yaml or source_text, not both")
    yaml_text = raw_spec if raw_spec is not None else raw_text
    if yaml_text is not None and raw_path is not None:
        raise ActuatorRefusal("give either spec_yaml/source_text or source_path, not both")
    if yaml_text is not None:
        _, canonical = validate_concept_spec_yaml(str(yaml_text))
        return str(folder / "concept.yaml"), canonical
    if raw_path is not None:
        candidate = Path(str(raw_path)).expanduser()
        if not candidate.is_file():
            raise ActuatorRefusal(f"source_path {raw_path!r} is not a file this server can read")
        _, canonical = validate_concept_spec_yaml(candidate.read_text(encoding="utf-8"))
        return str(folder / "concept.yaml"), canonical
    raise ActuatorRefusal("corpus-build requires spec_yaml (or source_path)")


def _resolve_job_source(
    kind: str, body: dict[str, Any], folder: Path
) -> tuple[str | None, str | None]:
    source_key = SOURCE_KEYS.get(kind)
    if kind == "pipeline":
        recipe_val = body.get("recipe")
        path = body.get("source_path")
        text = body.get("source_text")
        if sum(g is not None for g in (recipe_val, path, text)) != 1:
            raise ActuatorRefusal("give exactly one of recipe, source_path and source_text")
        if recipe_val is not None:
            return _validate_pipeline_recipe_source(recipe_val), None
        if path is not None:
            if not isinstance(path, str) or not Path(path).expanduser().is_file():
                raise ActuatorRefusal(f"source_path {path!r} is not a file this server can read")
            return str(Path(path).expanduser().resolve()), None
        return str(folder / "source.yaml"), text
    if source_key is not None:
        raw = body.get(source_key)
        if not raw or not isinstance(raw, str):
            raise ActuatorRefusal(f"give {source_key}, the model path or identifier for {kind}")
        if kind in FOLDER_SOURCES:
            return _validate_model_source(kind, source_key, raw), None
        candidate = Path(raw).expanduser()
        return (str(candidate.resolve()) if candidate.exists() else raw), None
    if (
        kind == "generate"
        and body.get("documents") is not None
        and body.get("source_path") is None
        and body.get("source_text") is None
    ):
        if not Path(str(body["documents"])).expanduser().exists():
            raise ActuatorRefusal(
                f"documents {body['documents']!r} is not a path this server can read"
            )
        return str(folder / "source.yaml"), _generation_spec(body)
    if kind == "corpus-build":
        return _resolve_corpus_build_source(body, folder)
    if kind == "corpus-pull":
        raw_src = str(body.get("source") or "").strip()
        if not raw_src:
            raise ActuatorRefusal("corpus-pull requires source")
        if raw_src.lower() == "jsonl":
            raw_path = body.get("source_path")
            if not raw_path:
                raise ActuatorRefusal("corpus-pull with source='jsonl' requires source_path")
            candidate = Path(str(raw_path)).expanduser()
            if not candidate.exists():
                raise ActuatorRefusal(
                    f"source_path {raw_path!r} is not a path this server can read"
                )
            return str(candidate.resolve()), None
        return raw_src, None
    if kind == "merge" and any(
        body.get(k) is not None for k in ("lora_soup", "super_adapter", "mode")
    ):
        merge_mode = body.get("mode")
        if merge_mode is not None and merge_mode not in ("lora_soup", "super_adapter"):
            raise ActuatorRefusal(
                f"merge mode {merge_mode!r} is not one of ['lora_soup', 'super_adapter']"
            )
        has_soup = body.get("lora_soup") is not None
        has_super = body.get("super_adapter") is not None
        if has_soup and has_super:
            raise ActuatorRefusal("choose either lora_soup or super_adapter, not both")
        if merge_mode == "lora_soup" and not has_soup:
            raise ActuatorRefusal("mode 'lora_soup' requires lora_soup adapter directory paths")
        if merge_mode == "super_adapter" and not has_super:
            raise ActuatorRefusal(
                "mode 'super_adapter' requires super_adapter adapter directory paths"
            )
        if body.get("source_path") is not None or body.get("source_text") is not None:
            raise ActuatorRefusal(
                (
                    "adapter composition (lora_soup / super_adapter) takes adapter "
                    "directories directly, not source_path or source_text"
                )
            )
        return None, None

    path = body.get("source_path")
    text = body.get("source_text")
    hub = body.get("source_hub") if kind == "train" else None
    if sum(g is not None for g in (path, text, hub)) != 1:
        sources = (
            "source_path, source_text and source_hub"
            if kind == "train"
            else "source_path and source_text"
        )
        raise ActuatorRefusal(f"give exactly one of {sources}")
    is_local_harbor = False
    if path is not None:
        candidate = Path(path).expanduser()
        is_local_harbor = (
            kind == "train"
            and candidate.is_dir()
            and bool(
                body.get("harness")
                or body.get("harness_opt")
                or body.get("coopt")
                or (candidate / "tasks").is_dir()
                or any(candidate.glob("*/task.toml"))
            )
        )
        if not is_local_harbor and not candidate.is_file():
            raise ActuatorRefusal(f"source_path {path!r} is not a file this server can read")
    suffix = train_suffix(body.get("source_name")) if kind in ROWS_KINDS else ".yaml"
    source = (
        str(folder / f"source{suffix}")
        if text is not None
        else str(hub)
        if hub is not None
        else f"harbor:{Path(path).expanduser().resolve()}"
        if is_local_harbor
        else str(Path(path).expanduser().resolve())
    )
    return source, text


def _build_job_flags(kind: str, body: dict[str, Any]) -> list[str]:
    opts: list[str] = []
    effective_body = body
    if kind == "train":
        mode = body.get("mode")
        if mode is not None and mode not in named.modes():
            raise ActuatorRefusal(f"mode {mode!r} is not one of {sorted(named.modes())}")
        named.compose([n for n in (mode, body.get("recipe")) if isinstance(n, str)])
        if mode is not None:
            opts.append(f"--{mode}")
        raw_gguf = body.get("gguf_file")
        val_gguf = (
            _validate_gguf_file_arg(raw_gguf, field="gguf_file") if raw_gguf is not None else None
        )
        raw_ov = body.get("overrides")
        val_ov_gguf = None
        if isinstance(raw_ov, dict) and raw_ov.get("gguf_file") is not None:
            val_ov_gguf = _validate_gguf_file_arg(raw_ov["gguf_file"], field="overrides.gguf_file")
            if val_ov_gguf != raw_ov["gguf_file"]:
                effective_body = {
                    **effective_body,
                    "overrides": {**raw_ov, "gguf_file": val_ov_gguf},
                }
        raw_model = body.get("model")
        if raw_model is not None:
            if not isinstance(raw_model, str):
                raise ActuatorRefusal(f"model {raw_model!r} is not a valid path or identifier")
            resolved_model = _validate_model_source(
                "train", "model", raw_model, gguf_file=val_gguf or val_ov_gguf
            )
            if resolved_model != raw_model or val_gguf != raw_gguf:
                effective_body = {
                    **effective_body,
                    "model": resolved_model,
                    **({"gguf_file": val_gguf} if val_gguf is not None else {}),
                }
        elif val_gguf is not None and val_gguf != raw_gguf:
            effective_body = {**effective_body, "gguf_file": val_gguf}
        opts += named.override_argv(effective_body.get("overrides") or {}) + _train_options(
            effective_body
        )
    elif kind in ("recipe", "pipeline") and body.get("gguf_file") is not None:
        val_gguf = _validate_gguf_file_arg(body["gguf_file"], field="gguf_file")
        if val_gguf != body["gguf_file"]:
            effective_body = {**effective_body, "gguf_file": val_gguf}
    elif kind == "export" and body.get("base_gguf") is not None:
        resolved_base = _validate_local_gguf_file(body["base_gguf"], field="base_gguf")
        if resolved_base != body["base_gguf"]:
            effective_body = {**effective_body, "base_gguf": resolved_base}
    elif kind == "corpus-pull":
        pp = effective_body.get("provider_project")
        if isinstance(pp, str) and pp.strip():
            opts.append(f"--project={pp.strip()}")
        raw_tags = effective_body.get("tag")
        tags = (
            raw_tags
            if isinstance(raw_tags, list)
            else ([raw_tags] if isinstance(raw_tags, str) else [])
        )
        opts.extend(f"--tag={t.strip()}" for t in tags if isinstance(t, str) and t.strip())
        for body_key, cli_flag in (("feedback", "--fb"), ("since", "--from"), ("until", "--to")):
            val = effective_body.get(body_key)
            if isinstance(val, str) and val.strip():
                opts.append(f"{cli_flag}={val.strip()}")
    opts += option_argv(kind, effective_body)
    if kind in ("corpus-build", "corpus-pull") and "--json" not in opts:
        opts.append("--json")
    return opts


def job_request(
    kind: str, body: dict[str, Any], folder: Path
) -> tuple[str | None, str | None, list[str]]:
    """Validate and resolve ``(source, pasted_text, flags)`` for a job request."""
    source, text = _resolve_job_source(kind, body, folder)
    return source, text, _build_job_flags(kind, body)


def _body_recipe_doc(body: dict[str, Any], text: str | None) -> dict[str, Any] | None:
    raw_text = text
    if raw_text is None:
        raw_ref = body.get("source_path") or body.get("recipe")
        if (isinstance(raw_ref, str)) and (raw_ref.strip()):
            cand = Path(raw_ref).expanduser()
            if not cand.is_file():
                with suppress(ActuatorRefusal):
                    cand = Path(_validate_pipeline_recipe_source(raw_ref))
            if cand.is_file():
                with suppress(OSError, UnicodeDecodeError):
                    raw_text = cand.read_text(encoding="utf-8")
    if not raw_text:
        return None
    doc = _parse_recipe_doc(raw_text)
    return doc if isinstance(doc, dict) else None


def _steps_recipe_engine(body: dict[str, Any], text: str | None) -> tuple[bool, str | None] | None:
    doc = _body_recipe_doc(body, text)
    if doc is None or not isinstance(doc.get("steps"), list):
        return None
    from actuator.recipes.stages import is_local_mlx_harness_step
    from actuator.server.readiness import _FROZEN_STEPS, frozen_pipeline, step_enabled

    if frozen_pipeline(doc):
        return False, None
    top_harness = doc.get("harness")
    engines: list[str | None] = []
    for step in doc["steps"]:
        if not isinstance(step, Mapping) or not step_enabled(step):
            continue
        step_kind = str(step.get("kind") or "").strip().lower()
        cfg = step.get("config") if isinstance(step.get("config"), Mapping) else {}
        inputs = step.get("inputs") if isinstance(step.get("inputs"), Mapping) else {}
        if (
            step_kind in _FROZEN_STEPS
            and not (step_kind == "harness_refine" and cfg.get("weights_frozen") is False)
            and "adapter" not in inputs
        ):
            continue
        if is_local_mlx_harness_step(step, top_harness=top_harness):
            engines.append("mlx")
            continue
        step_recipe = step.get("recipe") if isinstance(step.get("recipe"), Mapping) else {}
        training = (
            step_recipe.get("training") if isinstance(step_recipe.get("training"), Mapping) else {}
        )
        export_sec = (
            step_recipe.get("export") if isinstance(step_recipe.get("export"), Mapping) else {}
        )
        raw_eng = str(training.get("engine") or cfg.get("engine") or "").strip().lower()
        if not raw_eng and (
            (
                step_kind in ("export", "quantize")
                and str(cfg.get("format") or export_sec.get("format") or "").strip().lower()
                == "mlx"
            )
            or (
                step_kind == "eval_quantized"
                and str(cfg.get("runtime") or "").strip().lower() == "mlx"
            )
        ):
            raw_eng = "mlx"
        engines.append(
            "mlx"
            if raw_eng == "mlx"
            else (
                "unsloth"
                if raw_eng == "unsloth"
                else ("trl" if raw_eng in ("trl", "actuator") else None)
            )
        )
    if not engines:
        return False, None
    if all(e == "mlx" for e in engines):
        return True, "mlx"
    for preferred in ("unsloth", "trl"):
        if preferred in engines:
            return True, preferred
    return True, None


def _judges_mlx(body: dict[str, Any]) -> bool:
    from actuator import engine

    if engine.machine() != "mps":
        return False
    named_eval = body.get("eval")
    eval_list = (
        named_eval
        if isinstance(named_eval, list)
        else ([named_eval] if named_eval is not None else [])
    )
    if eval_list == ["heldout"]:
        return (
            body.get("device") is None
            and body.get("dtype") is None
            and body.get("kv_cache") is None
            and engine.unavailable("mlx") is None
        )
    if eval_list != ["quantized"]:
        return False
    runtime = body.get("runtime")
    if runtime not in (None, "auto"):
        return runtime == "mlx"
    art = body.get("artifact")
    if not isinstance(art, str) or not art:
        return False
    from actuator.eval.quantized import detect_runtime

    try:
        return detect_runtime(art) == "mlx"
    except ActuatorRefusal:
        return False


def engine_needed(kind: str, body: dict[str, Any], text: str | None) -> tuple[bool, str | None]:
    """Return ``(needs_engine, engine_name_or_none)`` for preflight refusal checks."""
    if kind == "train":
        if is_frozen_harness_opt(body):
            return False, None
        typed = (body.get("overrides") or {}).get("training.engine")
        return True, body.get("engine") or (typed if isinstance(typed, str) else None)
    if kind in ("recipe", "pipeline"):
        steps_engine = _steps_recipe_engine(body, text)
        if steps_engine is not None:
            return steps_engine
    if kind in ("recipe", "pipeline", "resume", "search"):
        return True, None
    if kind == "eval":
        if str(body.get("harness") or "").strip():
            return False, None
        return (True, "mlx") if _judges_mlx(body) else (True, "trl")
    if kind in ("merge", "abliterate", "convert", "steer", "diff", "data-filter"):
        return True, "trl"
    if kind == "export":
        form = export_form(body)
        if form in ("adapter", "lora-gguf"):
            return False, None
        if form == "mlx":
            return True, "mlx"
        from actuator import engine

        prefer_mlx = (
            engine.machine() == "mps"
            and engine.unavailable("mlx") is None
            and engine.unavailable("trl") is not None
        )
        if form == "gguf" and body.get("converter") and not body.get("imatrix"):
            from actuator.actuators.quantize import is_adapter

            needs_merge = bool(body.get("artifact")) and is_adapter(str(body["artifact"]))
            return needs_merge, ("mlx" if needs_merge and prefer_mlx else "trl")
        if form == "merged" and prefer_mlx:
            return True, "mlx"
        return True, "trl"
    if kind == "data-validate":
        return body.get("model") is not None, "trl"
    if kind == "generate":
        backend = body.get("backend")
        if backend is None and text is None and body.get("source_path"):
            with suppress(OSError):
                text = Path(str(body["source_path"])).read_text(encoding="utf-8")
        if backend is None and text is not None:
            import yaml

            with suppress(yaml.YAMLError):
                spec = yaml.safe_load(text)
                backend = spec.get("backend") if isinstance(spec, dict) else None
        return backend == "transformers", "trl"
    return False, None


def _refuse_agent_tasks_here(kind: str, body: dict[str, Any], text: str | None) -> None:
    if kind == "eval":
        runs = bool(str(body.get("harness") or "").strip())
    elif kind == "train":
        from actuator.server.readiness import request_needs

        runs = request_needs(body) is not None
    elif kind in ("recipe", "pipeline"):
        doc = _body_recipe_doc(body, text)
        if doc is None:
            runs = False
        else:
            from actuator.recipes.stages import runs_agent_tasks
            from actuator.server.readiness import normalize_steps_enabled

            runs = runs_agent_tasks(normalize_steps_enabled(doc))
    else:
        runs = False
    if not runs:
        return
    from actuator.harness.contracts import (
        DOCKER_UNAVAILABLE_CODE,
        container_runs_refusal,
        container_runtime_refusal,
    )
    from actuator.recipes.stages import AGENT_TASKS_PLATFORM_CODE

    platform_reason = container_runs_refusal()
    if platform_reason is not None:
        raise ActuatorRefusal(
            f"{platform_reason} Nothing was started.", code=AGENT_TASKS_PLATFORM_CODE
        )
    runtime_reason = container_runtime_refusal()
    if runtime_reason is not None:
        raise ActuatorRefusal(
            f"{runtime_reason} Nothing was started.", code=DOCKER_UNAVAILABLE_CODE
        )


def refuse_unequipped(kind: str, body: dict[str, Any], text: str | None) -> None:
    """Refuse a job before spawning if required engine, add-ons, tools, or Ollama are unavailable."""
    from actuator import engine

    _refuse_agent_tasks_here(kind, body, text)
    if kind in ("compress-rotate", "compress-prune", "compress-recover"):
        what = {
            "compress-rotate": "Offline weight rotation",
            "compress-prune": "MoE expert pruning",
            "compress-recover": "EoRA quality recovery",
        }[kind]
        refuse_missing_llmcompressor(what, allow_current_eora=(kind == "compress-recover"))
    elif kind == "export" and export_form(body) == "vllm":
        refuse_missing_llmcompressor("vLLM quantization export")
    else:
        if kind == "pipeline":
            lc_req = _pipeline_llmcompressor_requirement(_body_recipe_doc(body, text))
            if lc_req:
                refuse_missing_llmcompressor("This pipeline", allow_current_eora=(lc_req == "eora"))
    needed, which = engine_needed(kind, body, text)
    if needed:
        refused = engine.unavailable(which)
        if refused is not None:
            raise refused
    if kind == "abliterate" and str(body.get("engine") or "actuator").strip().lower() == "heretic":
        from actuator.doors import heretic
        from actuator.errors import installer_command

        program = heretic.program()
        if not program.is_file():
            raise ActuatorRefusal(
                (
                    "actuator abliterate --engine heretic runs heretic, which is not "
                    f"installed beside this Actuator (looked for {program}). Install Refusal "
                    "Removal from the app, or make an Actuator environment that has it with "
                    f"Actuator's installer ({installer_command('--with-heretic')}). Nothing "
                    "was started."
                ),
                code="addon_missing",
                facts={"addon": "heretic", "tool": "heretic", "path": str(program)},
                remedies=({"addon": "heretic"}, {"command": installer_command("--with-heretic")}),
            )
    gguf = kind == "export" and export_form(body) == "gguf"
    dynamic_gguf = gguf and (body.get("target_vram") is not None or body.get("max_kld") is not None)
    if dynamic_gguf and body.get("quant"):
        flags = [
            f
            for f, k in (("--target-vram", "target_vram"), ("--max-kld", "max_kld"))
            if body.get(k) is not None
        ]
        joined = " and ".join(flags)
        raise ActuatorRefusal(
            (
                f"quant cannot be combined with {joined}: dynamic GGUF sizing chooses the "
                f"quantization profile automatically. Leave out quant, or leave out {joined}. "
                "Nothing was started."
            ),
            code="compat_conflict",
            facts={"flags": ["--quant", *flags]},
        )
    if gguf and body.get("max_kld") is not None and body.get("no_judge") is True:
        raise ActuatorRefusal(
            (
                "max_kld selects the smallest GGUF profile meeting a KLD threshold, which "
                "requires KLD judging and cannot be combined with no_judge. Leave out "
                "no_judge, or use target_vram / quant instead. Nothing was started."
            ),
            code="compat_conflict",
            facts={"flags": ["--max-kld", "--no-judge"]},
        )
    if gguf and body.get("ollama"):
        from actuator.actuators.quantize import (
            GGUF_DEFAULT,
            ollama_names,
            refuse_taken_ollama,
            refuse_without_ollama,
        )

        refuse_without_ollama()
        if dynamic_gguf:
            types = [GGUF_DEFAULT]
        else:
            asked = body.get("quant") if isinstance(body.get("quant"), str) else GGUF_DEFAULT
            types = list(
                dict.fromkeys(t.strip().lower() for t in asked.split(",") if t.strip())
            ) or [GGUF_DEFAULT]
        refuse_taken_ollama(
            ollama_names(str(body["ollama"]), types), replace=body.get("ollama_replace") is True
        )
    if gguf and not body.get("converter") and engine.tools_missing():
        from actuator.actuators import _gguf_tools
        from actuator.actuators.quantize import tools_refusal

        if _gguf_tools.offline():
            raise tools_refusal(
                f"Exporting a GGUF file (and adding it to Ollama) needs llama.cpp's converter and "
                f"llama-quantize, which are not on this computer (looked in {engine.tools_dir()})."
            )
    if dynamic_gguf and body.get("converter"):
        from actuator.actuators import _gguf_tools
        from actuator.actuators.quantize import GGUF_DEFAULT, gguf_tools

        if _gguf_tools.offline():
            gguf_tools([GGUF_DEFAULT], converter=str(body["converter"]), verbose=False)
    if kind == "export" and export_form(body) == "mlx" and isinstance(body.get("artifact"), str):
        from actuator.actuators.quantize import mlx_ready

        mlx_ready(body["artifact"], export_anyway=bool(body.get("export_anyway")))
