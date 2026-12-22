# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Recipe, pipeline, conversion, vocab-trim, llm-compressor, vLLM, and abliteration guards."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

_CONVERT_CHECK_WORDS = {
    "chat": "the chat check",
    "long_context": "the long-text check",
    "verdict": "the comparison with the original",
}

_VLLM_FORMATS = frozenset({"vllm", "awq", "gptq", "autoround", "fp8", "nvfp4"})


def _convert_folder_for(artifact: Path) -> Path | None:
    resolved = artifact.expanduser().resolve(strict=False)
    for candidate in (resolved.parent, resolved):
        if (candidate / "convert_manifest.json").is_file() or (candidate / "gates.json").is_file():
            return candidate
    return None


def _convert_export_refusal(
    kind: str, outcome: str | None, blocked_by: list[str] | None, *, job_id: str | None = None
) -> ActuatorRefusal:
    verb = (
        "exported"
        if kind == "export"
        else ("uploaded" if kind == "push" else "compressed or exported")
    )
    subject = f"Conversion job {job_id}" if job_id else "This conversion"
    if outcome == "unverified":
        return ActuatorRefusal(
            (
                f"{subject}'s record does not verify: files it rests on changed after the run "
                f"wrote them, so its model cannot be {verb}. Nothing was started."
            )
        )
    if outcome == "blocked" and blocked_by:
        which = [_CONVERT_CHECK_WORDS.get(name, name) for name in blocked_by]
        named_checks = (
            ", ".join(which[:-1]) + " and " + which[-1] if len(which) > 2 else " and ".join(which)
        )
        return ActuatorRefusal(
            (
                f"{subject} was held back by {named_checks}, so its model cannot be {verb}. "
                "Nothing was started."
            )
        )
    return ActuatorRefusal(
        (
            f"{subject}'s checks have not all passed, so its model cannot be {verb}. Nothing "
            "was started."
        )
    )


def _is_trim_vocab_enabled(value: Any) -> bool:
    if value is None or value is False:
        return False
    return bool(value.strip()) if isinstance(value, str) else True


def _parse_recipe_doc(raw: str, *, suffix: str = "") -> Any:
    import tomllib

    import yaml

    if suffix.lower() == ".toml":
        with suppress(tomllib.TOMLDecodeError):
            return tomllib.loads(raw)
        return None
    with suppress(yaml.YAMLError):
        return yaml.safe_load(raw)
    with suppress(tomllib.TOMLDecodeError):
        return tomllib.loads(raw)
    return None


def _doc_requests_vocab_trim(doc: Any) -> bool:
    if not isinstance(doc, Mapping):
        return False
    exp = doc.get("export")
    if isinstance(exp, Mapping) and _is_trim_vocab_enabled(exp.get("trim_vocab")):
        return True
    stages = doc.get("stages")
    if isinstance(stages, list):
        for stage in stages:
            if not isinstance(stage, Mapping):
                continue
            if _is_trim_vocab_enabled(stage.get("trim_vocab")):
                return True
            if any(
                isinstance(n := stage.get(k), Mapping)
                and _is_trim_vocab_enabled(n.get("trim_vocab"))
                for k in ("config", "params")
            ):
                return True
    steps = doc.get("steps")
    if isinstance(steps, list):
        from actuator.server.readiness import step_enabled

        for step in steps:
            if not isinstance(step, Mapping) or not step_enabled(step):
                continue
            if _is_trim_vocab_enabled(step.get("trim_vocab")):
                return True
            if any(
                isinstance(n := step.get(k), Mapping)
                and _is_trim_vocab_enabled(n.get("trim_vocab"))
                for k in ("config", "params")
            ):
                return True
            sr = step.get("recipe")
            if isinstance(sr, Mapping) and _doc_requests_vocab_trim(sr):
                return True
    return False


def _yaml_file_requests_vocab_trim(path: Path) -> bool:
    with suppress(OSError, UnicodeDecodeError):
        return _doc_requests_vocab_trim(
            _parse_recipe_doc(path.read_text(encoding="utf-8"), suffix=path.suffix)
        )
    return False


def _enforce_vocab_trim_allowed() -> None:
    from actuator.server import settings

    if not settings.vocab_trim_allowed():
        raise ActuatorRefusal(settings.VOCAB_TRIM_LOCKED_REASON, code="vocab_trim_locked")


def _search_requests_vocab_trim(source: str | None, text: str | None) -> bool:
    doc: Any = None
    if text is not None:
        doc = _parse_recipe_doc(text, suffix=Path(source).suffix if source is not None else "")
    else:
        if source is not None:
            cand = Path(source).expanduser()
            if cand.is_file():
                with suppress(OSError, UnicodeDecodeError):
                    doc = _parse_recipe_doc(cand.read_text(encoding="utf-8"), suffix=cand.suffix)
    if not isinstance(doc, Mapping):
        return False
    if _doc_requests_vocab_trim(doc):
        return True
    space = doc.get("space")
    if isinstance(space, Mapping) and "export.trim_vocab" in space:
        dim = space["export.trim_vocab"]
        if isinstance(dim, Mapping):
            choices = dim.get("choices")
            if not isinstance(choices, list) or any(_is_trim_vocab_enabled(c) for c in choices):
                return True
        elif _is_trim_vocab_enabled(dim):
            return True
    for key in ("base", "base_recipe"):
        ref = doc.get(key)
        if not isinstance(ref, str) or not ref.strip():
            continue
        ref_path = Path(ref).expanduser()
        candidates = [
            ref_path,
            *(
                [Path(source).expanduser().parent / ref]
                if source is not None and not ref_path.is_absolute()
                else []
            ),
        ]
        if any(c.is_file() and _yaml_file_requests_vocab_trim(c) for c in candidates):
            return True
    return False


def _recipe_doc(source: str | None, text: str | None) -> dict[str, Any] | None:
    raw_text = text
    if raw_text is None and source is not None:
        with suppress(OSError, UnicodeDecodeError):
            raw_text = Path(source).read_text(encoding="utf-8")
    if not raw_text:
        return None
    doc = _parse_recipe_doc(
        raw_text, suffix=Path(source).suffix if text is None and source is not None else ""
    )
    return doc if isinstance(doc, dict) else None


def _eora_ready_here() -> bool:
    return all(
        importlib.util.find_spec(m) is not None
        for m in ("compressed_tensors", "torch", "transformers", "safetensors")
    )


def _pipeline_entries(doc: dict[str, Any] | None) -> list[tuple[str, Mapping[str, Any]]]:
    if doc is None:
        return []
    steps = doc.get("steps")
    if isinstance(steps, list):
        from actuator.server.readiness import step_enabled

        return [
            (
                str(s.get("kind") or "").strip().lower(),
                s.get("config") if isinstance(s.get("config"), Mapping) else {},
            )
            for s in steps
            if isinstance(s, Mapping) and step_enabled(s)
        ]
    stages = doc.get("stages")
    if isinstance(stages, list):
        return [
            (str(s.get("kind") or "").strip().lower(), s) for s in stages if isinstance(s, Mapping)
        ]
    return []


def _pipeline_llmcompressor_requirement(doc: dict[str, Any] | None) -> str | None:
    """Return ``'strict'`` (needs isolated llm-compressor), ``'eora'`` (EoRA-only), or ``None``."""
    needs_eora = False
    for sk, cfg in _pipeline_entries(doc):
        if sk in ("rotate", "prune", "prune_moe"):
            return "strict"
        if (
            sk in ("export", "quantize")
            and str(cfg.get("format") or cfg.get("runtime") or "").strip().lower() in _VLLM_FORMATS
        ):
            return "strict"
        if sk in ("recover", "recover_eora"):
            needs_eora = True
    return "eora" if needs_eora else None


def _pipeline_needs_llmcompressor(source: str | None, text: str | None) -> bool:
    req = _pipeline_llmcompressor_requirement(_recipe_doc(source, text))
    return req == "strict" or (req == "eora" and not _eora_ready_here())


def refuse_missing_llmcompressor(what: str, *, allow_current_eora: bool = False) -> None:
    from actuator.adapters import llmcompressor
    from actuator.errors import installer_command
    from actuator.server.addons import ADDONS_BY_NAME, ready_beside

    if allow_current_eora and _eora_ready_here():
        return
    python = llmcompressor.python()
    if ready_beside(ADDONS_BY_NAME["vllm-export"]):
        return
    raise ActuatorRefusal(
        (
            f"{what} runs llm-compressor in its own environment beside Actuator, which is not "
            f"installed (looked for {python}). Install vLLM Quantization from the app, or "
            "make an Actuator environment that has it with Actuator's installer ("
            f"{installer_command('--with-llmcompressor')}). Nothing was started."
        ),
        code="addon_missing",
        facts={"addon": "vllm-export", "tool": "llm-compressor", "path": str(python)},
        remedies=({"addon": "vllm-export"}, {"command": installer_command("--with-llmcompressor")}),
    )


def _pipeline_vllm_eval_info(source: str | None, text: str | None) -> tuple[bool, bool]:
    """Return ``(checks_vllm, needs_fp8_kv)`` for a ``steps:`` or ``stages:`` pipeline."""
    made: str | None = None
    made_kv: str | None = None
    checks = False
    fp8_kv = False
    for sk, cfg in _pipeline_entries(_recipe_doc(source, text)):
        raw_rt = str(cfg.get("runtime") or cfg.get("format") or "auto").strip().lower()
        kv = str(cfg.get("kv_quant") or "").strip().lower() or None
        if sk in ("export", "quantize"):
            fmt = (
                str(
                    cfg.get("format")
                    or cfg.get("runtime")
                    or ("gguf" if sk == "quantize" else "auto")
                )
                .strip()
                .lower()
            )
            if fmt != "passthrough":
                made = "vllm" if fmt in _VLLM_FORMATS else fmt
                made_kv = kv
        elif sk in ("recover", "recover_eora"):
            continue
        elif sk in ("eval", "eval_quantized"):
            eff_rt = made if raw_rt == "auto" else ("vllm" if raw_rt in _VLLM_FORMATS else raw_rt)
            if eff_rt == "vllm" or bool(str(cfg.get("vllm_base_url") or "").strip()):
                checks = True
                if (kv if kv is not None else made_kv) == "fp8":
                    fp8_kv = True
        elif not sk.startswith("eval_"):
            made = made_kv = None
    return checks, fp8_kv


def _pipeline_checks_vllm(source: str | None, text: str | None) -> bool:
    return _pipeline_vllm_eval_info(source, text)[0]


def _pipeline_vllm_needs_fp8_kv(source: str | None, text: str | None) -> bool:
    return _pipeline_vllm_eval_info(source, text)[1]


def _eval_checks_vllm(body: dict[str, Any]) -> bool:
    named_eval = body.get("eval")
    raw_items = (
        named_eval
        if isinstance(named_eval, (list, tuple))
        else ([named_eval] if named_eval is not None else [])
    )
    specs = {
        p.strip().lower()
        for item in raw_items
        if isinstance(item, str)
        for p in item.split(",")
        if p.strip()
    }
    if not (specs & {"quantized", "long-context", "agent-env"}):
        return False
    runtime = body.get("runtime")
    if runtime not in (None, "auto"):
        return runtime == "vllm"
    art = body.get("artifact")
    if not isinstance(art, str) or not art:
        return False
    from actuator.eval.quantized import detect_runtime

    try:
        return detect_runtime(art) == "vllm"
    except ActuatorRefusal:
        return False


def refuse_unchecked_vllm(*, require_vllm: bool = False) -> None:
    import platform

    from actuator.errors import install_command

    needed = ("vllm",) if require_vllm else ("vllm", "compressed_tensors")
    if any(importlib.util.find_spec(name) is not None for name in needed):
        return
    remedies: tuple[dict[str, str], ...] = ({"command": install_command("vllm")},)
    if platform.system() == "Linux":
        remedies = ({"addon": "vllm"}, *remedies)
    raise ActuatorRefusal(
        "Checking a copy made for a vLLM server runs it in vLLM, which is not installed here: "
        f"install vLLM from the app's Add-ons, or {install_command('vllm')}. Nothing was started.",
        code="addon_missing",
        facts={"addon": "vllm", "missing": ["vllm"]},
        remedies=remedies,
    )


def _abliterate_requires_expert_unlock(body: dict[str, Any]) -> bool:
    engine_name = str(body.get("engine") or "actuator").strip().lower()
    mode = str(body.get("mode") or "refusal").strip().lower()
    return engine_name == "heretic" or mode != "overrefusal"


def _pipeline_uses_abliteration(source: str | None, text: str | None) -> bool:
    doc = _recipe_doc(source, text)
    if doc is None:
        return False
    stages = doc.get("stages")
    if isinstance(stages, list):
        for stage in stages:
            if not isinstance(stage, dict):
                continue
            sk = str(stage.get("kind") or "").strip().lower()
            if sk == "surgery":
                s_method = str(stage.get("method") or "actuator").strip().lower()
                s_params = stage.get("params") if isinstance(stage.get("params"), dict) else {}
                s_mode = str(stage.get("mode") or s_params.get("mode") or "refusal").strip().lower()
                if s_method == "heretic" or s_mode != "overrefusal":
                    return True
            if sk == "train" and str(stage.get("method") or "").strip().lower() == "abliterate":
                return True
    steps = doc.get("steps")
    if isinstance(steps, list):
        from actuator.server.readiness import step_enabled

        for step in steps:
            if not isinstance(step, Mapping) or not step_enabled(step):
                continue
            if str(step.get("kind") or "").strip().lower() == "abliterate":
                return True
            cfg = step.get("config") if isinstance(step.get("config"), Mapping) else {}
            if str(cfg.get("method") or "").strip().lower() == "abliterate":
                return True
            sr = step.get("recipe") if isinstance(step.get("recipe"), Mapping) else {}
            stf = sr.get("transform") if isinstance(sr.get("transform"), Mapping) else {}
            if (
                str(stf.get("kind") or "").strip().lower() == "abliterate"
                or str(stf.get("method") or "").strip().lower() == "abliterate"
            ):
                return True
    tf = doc.get("transform")
    return isinstance(tf, dict) and (
        str(tf.get("method") or "").strip().lower() == "abliterate"
        or str(tf.get("kind") or "").strip().lower() == "abliterate"
    )


def _pipeline_kept_model(report: Path) -> tuple[Path, bool] | None:
    from actuator.server.summary import pipeline_model

    return pipeline_model(report)
