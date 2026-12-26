"""Shared block helpers: source folders, calibration rows, option checks, ACL and bundles."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from actuator.actuators import quantize
from actuator.adapters.specialist.policy import BUNDLE_MANIFEST_FILENAME, verify_bundle_manifest
from actuator.audit.receipt import write_receipt
from actuator.harness.refine import ReflectionLMConfig
from actuator.io.atomic import atomic_write_bytes
from actuator.recipes import compat, stages
from actuator.recipes.pipeline.state import Artifact, Options as RunOptions, Run, valid_scope
from actuator.recipes.pipeline.types import FlowError, read_json, refusal
from actuator.recipes.schema.fields import Count, Text, setting
from actuator.recipes.schema.options import Options
from actuator.recipes.schema.recipe import RecipeValidationError, problems_in
from actuator.recipes.stages import StepSpec
from actuator.recipes.traits import inspect_model_traits


class Reflects(Options):
    """Options for blocks where a reflection model proposes edits."""

    reflection_model: Text | None = setting(None, "Model that proposes the changes.")
    reflection_api_base: Text | None = setting(
        None, "Address of its server.", was=("reflection_base_url",)
    )
    reflection_max_tokens: Count | None = setting(None, "Longest answer it may give.")


def names_in(raw: Any) -> tuple[str, ...]:
    parts = raw.split(",") if isinstance(raw, str) else raw or ()
    return tuple(str(p).strip() for p in parts if str(p).strip())


def chosen(step: StepSpec, *names: str) -> dict[str, Any]:
    return {name: getattr(step.options, name) for name in names}


def settings_from(kind: type, step: StepSpec, **known: Any) -> Any:
    names = {f.name for f in dataclasses.fields(kind)}
    known |= {k: v for k, v in step.config.items() if k in names}
    try:
        return kind(**known)
    except ValidationError as exc:
        raise RecipeValidationError(f"step {step.id!r} ({step.kind})", problems_in(exc)) from None
    except ValueError as exc:
        raise FlowError(f"Step {step.id!r} ({step.kind}): {exc}.") from None


def weights_folder(run: Run, source: Artifact, *, export_anyway: bool = False) -> Path:
    return Path(
        quantize.resolve_model_source(
            source.ref, export_anyway=export_anyway or run.opts.export_anyway
        )
    )


def calibration_file(
    run: Run, step: StepSpec, source: Artifact, *, named: Any = None
) -> str | None:
    found = run.data_file(named or step.options.calibration_data or run.calibration_data)
    if found or source.calibration or source.run_dir is None:
        return found or source.calibration
    rows = quantize.training_rows(source.run_dir)
    return str(rows) if rows else None


def check_options(
    run: Run, step: StepSpec, block: str, options: Mapping[str, Any], source: Artifact
) -> None:
    traits = inspect_model_traits(source.ref or str(run.pipeline.model), allow_hub=False)
    for issue in compat.check(block, model=traits, options=options, draft=True).blocking:
        raise refusal(step, f"cannot run: {issue.message}", issue.code, block=block, **issue.facts)


def unlabelled_scope(step: StepSpec, default: str) -> str:
    keys = ("source_acl_scope", "data_acl_scope", "dataset_acl_scope")
    return valid_scope(next(filter(None, (getattr(step.options, k) for k in keys)), default))


def scope_of_rows(
    step: StepSpec,
    rows: Sequence[tuple[Any, Any]],
    default: str,
    target: str,
    path: Path,
    *,
    unlabelled: str = "",
) -> str:
    o = step.options
    known = [(valid_scope(s or unlabelled) if s or unlabelled else "", flag) for s, flag in rows]
    if o.require_weight_eligible:
        barred = sum(
            not (
                (o.weight_eligible if flag is None else flag)
                or (o.allow_public_without_flag and scope and stages.is_public_acl_scope(scope))
            )
            for scope, flag in known
        )
        if barred:
            why = f"cannot train on {barred} non-public row(s) of {path} without weight_eligible: true."
            raise refusal(step, why, ineligible_count=barred, path=str(path))
    return shared_scope(step, [s for s, _ in known if s], default, target, path)


def shared_scope(
    step: StepSpec, scopes: Sequence[str], default: str, target: str, path: Path
) -> str:
    named = sorted(set(scopes))
    shared = stages.intersect_acl_scopes(named) if named else default
    if shared is None:
        raise refusal(
            step,
            f"cannot mix the access scopes {', '.join(named)} of {path}.",
            acl_scopes=named,
            path=str(path),
        )
    if not stages.acl_allows_target(shared, target):
        raise refusal(
            step,
            f"cannot widen {path} ({shared!r}) to {target!r}.",
            data_acl_scope=shared,
            target_acl_scope=target,
        )
    return shared


def recorded_runs(step: StepSpec, source: Path, scope: str) -> list[Any]:
    from actuator.harness.traces import load_traces

    return load_traces(
        source,
        format=step.options.trace_format,
        acl_scope=unlabelled_scope(step, scope),
        weight_eligible=bool(step.options.weight_eligible),
    )


def reflection_config(asked: Reflects, opts: RunOptions) -> Any | None:
    model = str(
        opts.reflection_model
        or asked.reflection_model
        or os.environ.get("ACTUATOR_REFLECTION_MODEL")
        or ""
    ).strip()
    if not model:
        return None
    base = str(
        opts.reflection_api_base
        or asked.reflection_api_base
        or os.environ.get("ACTUATOR_REFLECTION_BASE_URL")
        or ""
    ).strip()
    extra = (
        {} if asked.reflection_max_tokens is None else {"max_tokens": asked.reflection_max_tokens}
    )
    return ReflectionLMConfig(model=model, base_url=base, **extra)


def stamp_bundle_acl(bundle: Path, scope: str, receipt: Path | None = None) -> str | None:
    scope = valid_scope(scope)
    manifest = bundle / "bundle_manifest.json"
    doc = None if manifest.is_symlink() else read_json(manifest)
    digest = None
    if doc is not None:
        body = (json.dumps({**doc, "acl_scope": scope}, indent=2, sort_keys=True) + "\n").encode()
        atomic_write_bytes(manifest, body)
        digest = hashlib.sha256(body).hexdigest()
    record = read_json(receipt) if receipt else None
    if receipt and record is not None:
        more = {"bundle_manifest_sha256": digest} if digest else {}
        write_receipt(receipt.parent, {**record, "acl_scope": scope, **more})
    return digest


def copy_bundle(source: Path, target: Path, kind: str) -> None:
    named = kind.removesuffix("_bundle")
    listed = verify_bundle_manifest(source, expected_kind=named)["files"]
    shutil.rmtree(target, ignore_errors=True)
    for name in (*listed, BUNDLE_MANIFEST_FILENAME):
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target / name)
    verify_bundle_manifest(target, expected_kind=named)
