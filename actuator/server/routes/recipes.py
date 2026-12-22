# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Recipes, Core-planner delegation, validation, train preview, describe, and env-check routes."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.planner import apply_pipeline_edits, build_block_catalog
from actuator.server.describe import draft_vibe_recipe, save_template_yaml
from actuator.server.jobs import Stopping, options
from actuator.server.learned import WAIT as PREVIEW_WAIT
from actuator.server.routes import (
    ServerContext,
    error_payload,
    finite_response,
    json_object,
    run_daemon,
)
from actuator.server.routes._recipes_catalog import (
    _catalog_defaults,
    _catalog_hardware_info,
    _catalog_stages,
    _catalog_steps,
    _harness_preset,
    _is_catalog_recipe_path as _is_catalog_recipe_path,
    _pipeline_hardware_note as _pipeline_hardware_note,
    _validate_single_doc as _validate_single_doc,
    _validate_stages_doc as _validate_stages_doc,
    _with_reflection as _with_reflection,
    validate_in_process,
)
from actuator.server.routes._recipes_preview import (
    _RAW_COMPAT_NOTE as _RAW_COMPAT_NOTE,
    _apply_train_preview_compat as _apply_train_preview_compat,
    _attach_single_recipe_compat as _attach_single_recipe_compat,
    _clean_preview_yaml as _clean_preview_yaml,
    _empty_preview,
    _merge_compat_reports as _merge_compat_reports,
    _normalize_preview_plan as _normalize_preview_plan,
    _preview_hub_models,
    _preview_prepare,
    _sanitize_preview_refusal as _sanitize_preview_refusal,
    _shown_compatibility as _shown_compatibility,
    _synthesize_agent_recipe,
    _train_preview_in_process,
    preview_compatibility,
    sanitize_preview_source_text as sanitize_preview_source_text,
)
from actuator.server.routes.models import listed_key

try:
    from fastapi import Request
except ModuleNotFoundError:
    Request = Any

logger = logging.getLogger(__name__)


def _present_environments() -> list[dict[str, Any]]:
    from actuator.probes.envs import list_environments

    out: list[dict[str, Any]] = []
    for item in list_environments():
        e = dict(item)
        name = str(e.get("name") or "")
        title = str(e.get("title") or e.get("name") or "")
        if title == name and ("-" in title or "_" in title or title.islower()):
            e["title"] = " ".join(p.capitalize() for p in re.split(r"[-_]+", title) if p)
        if isinstance(e.get("description"), str) and "`" in e["description"]:
            e["description"] = e["description"].replace("`", "")
        out.append(e)
    return out


def register_recipe_routes(app: Any, ctx: ServerContext) -> None:
    """Register Core-planner, recipe catalog, validate, describe, options, preview, and env-check routes."""

    @app.get("/v0/pipeline/blocks", tags=["Recipes"], response_model=None)
    def get_pipeline_blocks():
        return finite_response(build_block_catalog())

    @app.post("/v0/pipeline/plan", tags=["Recipes"], response_model=None)
    async def post_pipeline_plan(request: Request):
        body = await json_object(request)

        def _plan() -> dict[str, Any]:
            edited = apply_pipeline_edits(
                body.get("source_text") if isinstance(body.get("source_text"), str) else None,
                doc=body.get("doc") if isinstance(body.get("doc"), Mapping) else None,
                operations=body.get("operations")
                if isinstance(body.get("operations"), list)
                else None,
            )
            validation = validate_in_process({"source_text": edited["yaml"]})
            return {**edited, "validation": validation}

        return finite_response(await asyncio.to_thread(_plan))

    @app.post("/v0/validate", tags=["Recipes"], response_model=None)
    async def post_validate(request: Request):
        return finite_response(
            await asyncio.to_thread(validate_in_process, await json_object(request))
        )

    @app.get("/v0/recipes", tags=["Recipes"], response_model=None)
    def get_recipes():
        from actuator.recipes.catalog import fetch_catalog, list_catalog
        from actuator.recipes.named import flag, listing

        listed = listing()
        for entry in listed["keys"]:
            entry["flag"] = flag(entry["key"])
        try:
            entries = list_catalog()
        except ActuatorRefusal:
            entries = None
        catalog = None if entries is None else []
        for entry in entries or ():
            try:
                path: str | None = str(fetch_catalog(str(entry.get("id", ""))))
            except ActuatorRefusal:
                path = None
            avail, hw_note = _catalog_hardware_info(path)
            shown: dict[str, Any] = {
                **entry,
                **_catalog_defaults(path),
                "path": path,
                "available": avail,
                "hardware_note": hw_note,
                "preset": _harness_preset(path),
            }
            st = _catalog_stages(path)
            if st is not None:
                shown["stages"] = st
            sd = _catalog_steps(path)
            if sd is not None:
                shown["steps"] = sd
            catalog.append(shown)
        listed["catalog"] = catalog
        return finite_response(listed)

    @app.post("/v0/describe/draft", tags=["Recipes"], response_model=None)
    async def post_describe_draft(request: Request):
        return finite_response(
            await asyncio.to_thread(draft_vibe_recipe, await json_object(request))
        )

    @app.post("/v0/describe/templates", tags=["Recipes"], status_code=201, response_model=None)
    async def post_describe_template(request: Request):
        body = await json_object(request)
        saved = await asyncio.to_thread(
            save_template_yaml,
            ctx.store.root,
            str(body.get("name") or ""),
            str(body.get("recipe_yaml") or ""),
        )
        return finite_response(saved, status_code=201)

    @app.post("/v0/env/check", tags=["Recipes"], response_model=None)
    async def post_env_check(request: Request):
        body = await json_object(request)
        raw_env = body.get("environment")
        if not isinstance(raw_env, str) or not raw_env.strip():
            raise ActuatorRefusal(
                (
                    "give environment, such as env:math-verify, vf:<name>, harbor:<dataset>, "
                    "or openenv:<url>"
                )
            )
        raw_max = body.get("max_tasks", 8)
        if raw_max is None:
            max_tasks = 8
        elif isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max < 1:
            raise ActuatorRefusal("max_tasks must be a positive integer")
        else:
            max_tasks = min(raw_max, 128)

        def _check() -> dict[str, Any]:
            from actuator.probes.envs import load_environment
            from actuator.probes.integrity import run_env_integrity_check

            env = load_environment(raw_env.strip())
            try:
                return run_env_integrity_check(env, max_tasks=max_tasks).to_dict()
            finally:
                if callable(getattr(env, "close", None)):
                    with suppress(Exception):
                        env.close()

        return finite_response(await asyncio.to_thread(_check))

    @app.get("/v0/train/options", tags=["Recipes"], response_model=None)
    async def get_train_options():
        return finite_response(
            {
                "options": await asyncio.to_thread(options, "train"),
                "environments": await asyncio.to_thread(_present_environments),
            }
        )

    @app.get("/v0/jobs/options", tags=["Jobs"], response_model=None)
    async def get_job_options(kind: str = "train"):
        return finite_response({"kind": kind, "options": await asyncio.to_thread(options, kind)})

    @app.post("/v0/train/preview", tags=["Recipes"], response_model=None)
    async def post_train_preview(request: Request):
        body = await json_object(request)

        def _warm() -> tuple[str, dict[str, Any] | None, bool]:
            from actuator.recipes import hardware
            from actuator.server.settings import offline_now

            cmd, early = _preview_prepare(body)
            if early is not None or offline_now():
                return cmd, early, False
            deadline = time.monotonic() + PREVIEW_WAIT
            models = _preview_hub_models(body)
            ov = body.get("overrides") if isinstance(body.get("overrides"), dict) else {}
            has_model = bool(body.get("model") or ov.get("model"))
            has_recipe = bool(body.get("recipe"))
            if not has_model and not has_recipe:
                dinfo = ctx.listed.get(
                    listed_key(hardware.detect()), wait=max(0.0, deadline - time.monotonic())
                )
                if dinfo is None:
                    return (
                        cmd,
                        _empty_preview(cmd, compatibility=preview_compatibility(body)),
                        False,
                    )
                dm = dinfo.get("default_model")
                if isinstance(dm, dict) and isinstance(dm.get("id"), str):
                    spec = (
                        f"{dm['id']}@{dm['revision']}"
                        if isinstance(dm.get("revision"), str) and dm["revision"]
                        else dm["id"]
                    )
                    if spec not in models and not Path(spec).expanduser().is_dir():
                        models.append(spec)
            for spec in models:
                meta = ctx.model_meta.get((spec, False), wait=max(0.0, deadline - time.monotonic()))
                if meta is None:
                    return (
                        cmd,
                        _empty_preview(cmd, compatibility=preview_compatibility(body)),
                        False,
                    )
                if not meta.get("ok") and meta.get("refusal") is not None:
                    return (
                        cmd,
                        _empty_preview(
                            cmd, refused=meta["refusal"], compatibility=preview_compatibility(body)
                        ),
                        False,
                    )
            hub = body.get("source_hub")
            remote_ds = (
                isinstance(hub, str)
                and bool(hub.strip())
                and not hub.strip().startswith(("example:", "env:", "vf:", "harbor:", "openenv:"))
            )
            return cmd, None, (remote_ds or bool(models) or not has_model or has_recipe)

        try:
            cmd, early, may_hit = await run_daemon(_warm, stopping=ctx.stopping)
            try:
                result = await run_daemon(
                    _train_preview_in_process,
                    body,
                    stopping=ctx.stopping,
                    timeout=PREVIEW_WAIT if (early is not None or may_hit) else None,
                    on_late=(lambda: ctx.store.events.publish("models.changed", {}))
                    if (early is None and may_hit)
                    else None,
                )
            except TimeoutError:
                result = (
                    early
                    if early is not None
                    else _empty_preview(cmd, compatibility=preview_compatibility(body))
                )
            if result.get("recipe") is None:
                disp = str(
                    body.get("source_hub")
                    or body.get("source_path")
                    or body.get("source_name")
                    or "<source>"
                )
                synth = _synthesize_agent_recipe(body, disp)
                if synth is not None:
                    result["recipe"] = synth
            from actuator.server.readiness import readiness, request_needs

            result["readiness"] = await run_daemon(
                lambda: readiness(request_needs(body)), stopping=ctx.stopping
            )
        except Stopping:
            return finite_response(
                error_payload("refused", "the server is stopping"), status_code=503
            )
        return finite_response(result)
