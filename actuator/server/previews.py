# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""What a training request would run: its recipe, settings, fit and anything that stops it."""

from __future__ import annotations

import contextlib
import logging
import os
import shlex
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator import engine
from actuator.errors import ActuatorRefusal, as_refusal, refusal_record
from actuator.harness import contracts
from actuator.recipes import compat, hardware
from actuator.recipes.stages import AGENT_TASKS_PLATFORM_CODE
from actuator.server.jobs.guards import plays_agent_tasks, recipe_document, request_needs
from actuator.server.jobs.kinds import KINDS, is_frozen_harness_opt, job_request, parse_argv
from actuator.server.routes_models import listed_key
from actuator.server.settings import offline_now
from actuator.server.summary import part
from actuator.server.web import Context, load_transformers

logger = logging.getLogger(__name__)
WAIT = 2.0
_TASKS = ("harbor:", "env:", "vf:")


def _asked(body: Mapping[str, Any], *names: str) -> Any:
    """The first of ``names`` a request gives, as a setting of its own or among its overrides."""
    given = (body, part(body, "overrides"))
    return next((g[n] for n in names for g in given if g.get(n) not in (None, "")), None)


def _blank(command: str, refused: ActuatorRefusal | None = None) -> dict[str, Any]:
    return {
        "recipe": None,
        "settings": None,
        "split": None,
        "command": command,
        "out": None,
        "estimate": None,
        "refused": None if refused is None else refusal_record(refused),
        "plan": None,
        "compatibility": None,
    }


def _not_installed(name: Any) -> dict[str, Any]:
    return {
        "engine": name,
        "engine_installed": False,
        "steps": None,
        "quant_4bit": None,
        "notes": [],
    }


def _missing_engine(body: Mapping[str, Any]) -> tuple[str | None, ActuatorRefusal | None]:
    if is_frozen_harness_opt(body):
        return None, None
    named = _asked(body, "engine", "training.engine")
    return named, engine.unavailable(named)


def _command(body: dict[str, Any], folder: Path) -> tuple[str, str | None, str, str, Any]:
    """A request's source file, pasted text, the name to show for it, command and arguments."""
    source, text, flags = job_request("train", body, folder)
    named = str(source if text is None else body.get("source_name") or Path(str(source)).name)
    where = ["--dry-run", "--json", "--out", str(folder / "out")]
    args = parse_argv([*KINDS["train"].verb, str(source), *flags, *where])
    return str(source), text, named, shlex.join(["actuator", "train", named, *flags]), args


def _sanitize_preview_source_text(
    value: str, *, source: str, folder: Path, display_source: str
) -> str:
    """``value`` without this server's temporary paths, resolved or not."""
    paths = {str(Path(source).resolve()): display_source, source: display_source}
    for root in (str(folder.resolve()), str(folder)):
        paths |= {root + os.sep: "", root: display_source}
    for path, shown in paths.items():
        value = value.replace(path, shown)
    return value


def _compatibility(
    body: Mapping[str, Any], recipe: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """How the parts of a request go together: from its recipe, else from what it asks for."""
    agents = request_needs(body) is not None or plays_agent_tasks(recipe)
    if agents and contracts.container_runs_refusal():
        return None
    if recipe is None:
        goal = body.get("goal")
        source = str(body.get("source_hub") or body.get("source_path"))
        quant = _asked(body, "quant", "quantization")
        adapts = quant or body.get("engine") in ("mlx", "unsloth")  # these train LoRA only
        recipe = {
            **({"lora": {}} if adapts else {}),
            "quantization": quant,
            "transform": {
                "kind": goal if goal not in (None, "auto") else "grpo" if agents else "sft",
                **({"environment": source} if source.startswith(_TASKS) else {}),
            },
            **({"training": {"engine": body["engine"]}} if body.get("engine") else {}),
        }
    given = {"model": _asked(body, "model"), "harness": _asked(body, "harness"), **recipe}
    given = {key: value for key, value in given.items() if value is not None}
    try:
        return compat.check(given, machine=hardware.detect(), looks_up=False).to_dict()
    except (ActuatorRefusal, KeyError, TypeError, ValueError) as exc:
        logger.warning("an unfinished request's compatibility could not be checked: %s", exc)
        return None


def full_preview(body: dict[str, Any]) -> dict[str, Any]:
    """What `actuator train --dry-run` says of a request, with how its parts go together."""
    from actuator.cli import _main as cli_main

    load_transformers()
    with tempfile.TemporaryDirectory(prefix="actuator-preview-") as made:
        folder = Path(made)
        source, text, named, command, args = _command(body, folder)
        if text is not None:
            Path(source).write_text(text, encoding="utf-8")
        preview = _blank(command)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                cli_main._train(args, preview)
                preview["command"] = command
        except Exception as exc:
            refusal = as_refusal(exc)
            if refusal is None:
                raise
            preview["refused"] = refusal_record(refusal)

        def shown(value: Any) -> Any:
            if isinstance(value, dict):
                return {key: shown(item) for key, item in value.items()}
            if not isinstance(value, str):
                return value
            return _sanitize_preview_source_text(
                value, source=source, folder=folder, display_source=named
            )

        split = [str(root / "out" / "data" / "train.jsonl") for root in (folder.resolve(), folder)]
        for path in split:
            preview["recipe"] = preview["recipe"] and preview["recipe"].replace(path, named)
        preview["recipe"] = shown(preview["recipe"])
        if text is not None:
            preview["refused"] = shown(preview["refused"])
    agents = request_needs(body) is not None
    plan = preview["plan"] or {}
    checked = plan.pop("compatibility", None)
    refused = preview["refused"]
    name, missing = _missing_engine(body)
    if missing is not None:
        if refused is None or refused["code"] == "engine_missing":
            refused = refusal_record(missing)
        return {
            **_blank(command),
            "split": preview["split"],
            "recipe": preview["recipe"] if agents else None,
            "refused": refused,
            "plan": _not_installed(name),
            "compatibility": checked
            or _compatibility(body, recipe_document(None, preview["recipe"]) if agents else None),
        }
    if refused is not None and refused["code"] == "engine_missing":
        preview["plan"] = _not_installed(refused["facts"].get("engine"))
    elif refused is None and plan and not plan["engine_installed"]:
        needed = plan["engine"]
        absent = engine.refusal(None) if needed == "trl" else engine.unavailable(needed)
        preview["refused"] = refusal_record(absent or engine.refusal(needed))
    checks = agents or not preview["refused"]
    recipe = recipe_document(None, preview["recipe"]) if checks else None
    return {**preview, "compatibility": checked or _compatibility(body, recipe), "out": None}


def _hub_models(body: Mapping[str, Any]) -> list[str]:
    """The models a request names that are on Hugging Face rather than on this computer."""
    asked = (("model",), ("teacher", "transform.teacher_model"), ("tokenizer",))
    named = [str(_asked(body, *names) or "").strip() for names in asked]
    return [
        name
        for name in dict.fromkeys(filter(None, named))
        if not name.lower().endswith(".gguf") and not Path(name).expanduser().exists()
    ]


def quick_preview(ctx: Context, body: dict[str, Any]) -> tuple[dict[str, Any], bool, bool]:
    """What is known of a request without waiting: its command, whether that already settles it,
    and whether the full preview may have to wait for Hugging Face."""
    with tempfile.TemporaryDirectory(prefix="actuator-preview-check-") as folder:
        command = _command(body, Path(folder))[3]
    blocked = contracts.container_runs_refusal()
    if blocked is not None and request_needs(body) is not None:
        said = f"{blocked} Nothing was written."
        return _blank(command, ActuatorRefusal(said, code=AGENT_TASKS_PLATFORM_CODE)), True, False
    name, missing = _missing_engine(body)
    preview = {**_blank(command, missing), "compatibility": _compatibility(body)}
    if missing is not None:
        return {**preview, "plan": _not_installed(name)}, True, False
    if offline_now() or body.get("source_text") is not None:
        return preview, False, False
    ends = time.monotonic() + WAIT
    models = _hub_models(body)
    chosen = bool(_asked(body, "model") or body.get("recipe"))
    if not chosen:
        wait = max(0.0, ends - time.monotonic())
        listed = ctx.listed.get(listed_key(hardware.detect()), wait=wait)
        if listed is None:
            return preview, True, False
        default = listed["default_model"]
        revision = f"@{default['revision']}" if default.get("revision") else ""
        models += [f"{default['id']}{revision}"] if default.get("id") else []
    for model in models:
        known = ctx.model_meta.get(model, wait=max(0.0, ends - time.monotonic()))
        if known is None or known["refusal"] is not None:
            return {**preview, "refused": known and known["refusal"]}, True, False
    data = str(body.get("source_hub") or "").strip()
    local = not data or data.startswith(("example:", "openenv:", *_TASKS))
    return preview, False, bool(models) or not local or not chosen or bool(body.get("recipe"))
