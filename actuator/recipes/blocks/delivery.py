"""``export``, ``quantize`` and ``bundle`` delivery blocks."""

from __future__ import annotations

import itertools
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.actuators import _quantize_source as qsource, quantize
from actuator.eval.harness_verdict import write_harness_bundle
from actuator.io.safe_tree import seal_tree
from actuator.kernels.serving_kit import verify_serving_kit
from actuator.recipes.blocks import _common as common
from actuator.recipes.blocks.harness import trained_reasoning
from actuator.recipes.contracts import BUNDLE_PACKS, EXPORT_READS, PACKED
from actuator.recipes.pipeline import state, types as flow
from actuator.recipes.pipeline.state import Artifact, Outcome, Run
from actuator.recipes.registry import STEP_BLOCKS
from actuator.recipes.schema.fields import setting
from actuator.recipes.schema.options import File, Options, Scope, Unread, one_of
from actuator.recipes.stages import StepSpec, parse_step_input_ref

_FOLDERS = {"adapter": flow.EXPORT_ADAPTER_DIR, "merged": "export-native"}
_KINDS = tuple(k for k in state.BARE_ORDER if k in STEP_BLOCKS["bundle"].accepts)
_LAYOUT = {
    "adapter": ("adapter", "has_adapter", "adapters"),
    "harness_patch": ("harness_patch", "has_harness_patch", "harness_patches"),
    "lora_gguf": ("lora-gguf", "has_lora_gguf", "lora_gguf_artifacts"),
    "merged": ("model", "has_merged_model", "merged_models"),
    "serving_kit": ("serving_kit", "has_serving_kit", "serving_kits"),
}
_FOR_THE_RULES = frozenset({"eval_data", "export_anyway", "model"})
Items = Sequence[tuple[str, Artifact]]


class Exports(Options):
    format: one_of("passthrough", "adapter", "merged", "bundle", "cartridge_bundle", *PACKED) = (
        setting("passthrough", "What to write.")
    )
    bundle: File = setting(None, "Bundle to pass on.")
    input: File = setting(None, "Folder to pass on.")
    export_anyway: bool = setting(False, "Go on with a model that its check held back.")


class Bundles(Options):
    include_verifiers_manifest: bool = setting(True, "Pack a list of the verifiers.")
    acl_scope: Scope = setting(None, "Who may read it.")
    format: Unread = setting(None, "A bundle always holds what it is given.")


def run_export(run: Run, step: StepSpec, out: Path) -> Outcome:
    named = step.config.get("bundle") or step.config.get("input")
    if step.inputs:
        ((key, ref),) = step.inputs.items()
        source = run.resolve(step, key, ref, state.BARE_ORDER, keeps_scope=True)
    elif named:
        kind = "cartridge_bundle" if step.config.get("bundle") else "adapter"
        source = run.use(run.at(named, default=kind), keeps_scope=True)
    else:
        found = run.active or run.latest(*flow.SPECIALIST_BUNDLES)
        source = found and run.use(found, keeps_scope=True)
    if source is None or source.path is None or not source.path.exists():
        gone = f": {source.ref} does not exist" if source and source.ref else ""
        raise flow.refusal(
            step,
            f"has no input artifact to export{gone or (': nothing was kept' if source else '')}.",
        )
    fmt = step.options.format
    if source.kind not in EXPORT_READS.get(fmt, (source.kind,)):
        why = f"needs {' or '.join(EXPORT_READS[fmt])} for format {fmt!r}, got {source.kind!r}."
        raise flow.refusal(step, why, "artifact_kind_mismatch")
    if fmt in flow.QUANT_KINDS and source.kind != fmt:
        made, metrics = quantized(run, step, out, source, None)
        return Outcome([made], metrics, detail=f"export:{made.kind}")
    metrics = {"format": fmt, "source_kind": source.kind}
    if source.kind in flow.SPECIALIST_BUNDLES:
        common.copy_bundle(source.path, out / source.kind, source.kind)
        return Outcome([replace(source, path=out / source.kind)], metrics)
    anyway = step.options.export_anyway or run.opts.export_anyway
    qsource.verify_delivered(source.path, export_anyway=anyway)
    if fmt == "merged" and source.kind != "merged":
        adapter = source.path
        if source.kind == "lora_gguf":
            adapter = source.peft or source.path.parent.parent / flow.EXPORT_ADAPTER_DIR
            if not (adapter / "adapter_config.json").is_file():
                why = f"got {source.path}, a GGUF adapter with no PEFT adapter beside it to merge."
                raise flow.refusal(step, why, "compat_conflict")
            qsource.verify_delivered(adapter, export_anyway=anyway)
        merged = Path(quantize.merged(source.run_dir, adapter, out / "model"))
        return Outcome([replace(source, kind="merged", path=merged, peft=None)], metrics)
    if source.path.is_file():
        target = Path(shutil.copy2(source.path, out / source.path.name))
    else:
        target = out / _FOLDERS.get(source.kind, f"export-{source.kind}")
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(source.path, target)
    return Outcome([replace(source, path=target)], metrics)


def run_bundle(run: Run, step: StepSpec, out: Path) -> Outcome:
    items, verdicts = _contents(run, step)
    scope = run.scope(step)
    adapters = [m for _, m in items if m.kind == "adapter"]
    patches = [m for _, m in items if m.kind == "harness_patch"]
    judged = next((m for _, m in verdicts if hasattr(m.obj, "primary_metric")), None)
    patch = patches[0].obj if len(patches) == 1 else None
    record: dict[str, Any] = {}
    if step.options.include_verifiers_manifest:
        checked = run.latest("quarantine_report")
        seen = checked and checked.step_id not in run.hidden_from(scope)
        record = {
            "pipeline_id": run.pipeline.run.id,
            "acl_scope": scope,
            "split_digests": run.split_digests,
            "test_reads": run.test_reads,
            **({"hygiene": flow.read_json(checked.path)} if seen else {}),
        }
    reasoning = trained_reasoning(adapters) or {"effort": None, "thinking": None}
    bundle = write_harness_bundle(
        out,
        adapter_dir=adapters[0].path if len(adapters) == 1 else None,
        harness_patch=patch,
        verifiers_manifest=record,
        verdict=judged and judged.obj,
        acl_scope=scope,
        trained_reasoning=reasoning,
    )
    placed = ([adapters[0]] if len(adapters) == 1 else []) + (patches if patch else [])
    facts = _pack(bundle, [item for item in items if item[1] not in placed])
    facts |= _pack_verdicts(run, bundle, [v for v in verdicts if v[1] is not judged], judged)
    unproven = [tag for tag, m in items if m.unproven]
    if unproven:
        facts["not_promoted"] = unproven
    if facts:
        seal_tree(bundle, {**(flow.read_json(bundle / "bundle_manifest.json") or {}), **facts})
    metrics = {
        "acl_scope": scope,
        "delivered_models": sorted(
            {state.same_ref(m.path) for _, m in items if m.kind in state.MODEL_KINDS}
        ),
        "delivered_patches": sorted(state.same_ref(m.path) for m in patches),
    }
    holds = tuple(m.key for _, m in (*items, *verdicts) if m.step_id or m.kind != "verdict")
    return Outcome(
        [Artifact("bundle", bundle, acl=scope, reasoning=reasoning, holds=holds)],
        metrics,
        detail=str(bundle),
    )


def _contents(run: Run, step: StepSpec) -> tuple[Items, Items]:
    given = [_input(run, step, key, ref) for key, ref in step.inputs.items()]
    verdicts = [e for e in given if e[1].kind == "verdict"]
    items = [e for e in given if e[1].kind != "verdict"]
    if not items:
        newest = next(filter(None, (run.latest(*ks) for ks in BUNDLE_PACKS)), None)
        items = [("latest", run.use(newest))] if newest else []
    if not verdicts:
        source = run.upstream(*(m.step_id or m.key[1] for _, m in items))
        hidden = run.hidden_from(run.scope(step))
        found = [
            a
            for a in run.made
            if a.kind == "verdict"
            and a.step_id not in hidden
            and {*map(run.origin, a.scored)} <= source
        ]
        found.sort(key=lambda a: a.obj is not None)
        verdicts = [(a.step_id, run.use(a)) for a in found[-1:]]
    items = _named(e for e in items if e[1].path is not None)
    for _, made in items:
        _check(step, made)
    return items, _named(verdicts)


def _named(given: Iterable[tuple[str, Artifact]]) -> Items:
    kept: list[tuple[str, Artifact]] = []
    for tag, made in given:
        if made not in [other for _, other in kept]:
            taken = {n for n, other in kept if other.kind == made.kind}
            names = itertools.chain((tag,), (f"{tag}-{n}" for n in itertools.count(2)))
            kept.append((next(n for n in names if n not in taken), made))
    return kept


def _clean_tag(raw: Any) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw).strip()).strip("._-") or "item"


def _input(run: Run, step: StepSpec, key: str, ref: Any) -> tuple[str, Artifact]:
    parsed = parse_step_input_ref(ref, known_step_ids={s.id for s in run.steps})
    wanted = state.key_of(key)
    if parsed and parsed[0] == "step":
        found = run.resolve(
            step, key, ref, (wanted,) if wanted in _KINDS and not parsed[2] else _KINDS
        )
        if found.path is None and found.obj is not None:
            found = replace(found, path=Path(found.obj.patch_dir))
        return _clean_tag(parsed[1]), found
    found = run.resolve(step, key, ref, _KINDS)
    if found.kind in flow.SPECIALIST_BUNDLES:
        found = run.use(replace(found, acl=found.acl or "restricted:unknown"))
    elif wanted in _KINDS:
        found = replace(found, kind=wanted)
    elif wanted not in ("model", "model_path"):
        raise flow.refusal(
            step, f"cannot pack its input {key!r}.", "unsupported_bundle_artifact", input=key
        )
    return _clean_tag(found.step_id or key), found


def _check(step: StepSpec, made: Artifact) -> None:
    path = made.path
    here = (path.is_dir() and made.kind != "lora_gguf") or (
        made.kind in ("lora_gguf", *flow.QUANT_KINDS) and path.is_file()
    )
    if not here and not hasattr(made.obj, "patch_id"):
        raise flow.refusal(step, f"cannot find its {made.kind} input {path}.")
    if (
        made.kind == "merged"
        and state.kind_on_disk(path) == "adapter"
        and not (path / "config.json").is_file()
    ):
        raise flow.refusal(
            step, f"was given the unmerged adapter {path} as merged weights.", "compat_conflict"
        )
    if made.kind == "serving_kit":
        intact, problems = verify_serving_kit(path)
        if not intact:
            why = f"cannot pack the altered serving kit {path}: {'; '.join(problems)}."
            raise flow.refusal(step, why, "invalid_serving_kit", problems=list(problems))


def _pack(bundle: Path, items: Items) -> dict[str, Any]:
    facts: dict[str, Any] = {}
    for kind in dict.fromkeys(m.kind for _, m in items):
        same = [(t, m) for t, m in items if m.kind == kind]
        placed = [{"id": t, "path": _copy(bundle, t if len(same) > 1 else "", m)} for t, m in same]
        if kind in flow.QUANT_KINDS:
            facts |= {"has_quantized_model": True, "quantized_format": kind}
            facts.setdefault("quantized_artifacts", []).extend(
                {**e, "format": kind} for e in placed
            )
        elif kind in flow.SPECIALIST_BUNDLES:
            facts["specialist_kind"] = kind
            facts.setdefault("specialist_bundles", []).extend({**e, "kind": kind} for e in placed)
        else:
            _, has, listed = _LAYOUT[kind]
            facts |= {
                has: True,
                listed: placed,
                **({"model_kind": kind} if kind == "merged" else {}),
            }
    return facts


def _copy(bundle: Path, tag: str, made: Artifact) -> str:
    kind = made.kind
    source = made.path
    folder = _LAYOUT[kind][0] if kind in _LAYOUT else kind
    if source.is_file():
        place = "/".join(
            p for p in ("quantized" if kind in flow.QUANT_KINDS else folder, tag, source.name) if p
        )
        (bundle / place).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, bundle / place)
        return place
    folder = f"quantized-{kind}" if kind in flow.QUANT_KINDS else folder
    place = f"{folder}-{tag}" if tag else folder
    if kind in flow.SPECIALIST_BUNDLES:
        common.copy_bundle(source, bundle / place, kind)
        return place
    if source.is_dir():
        shutil.copytree(source, bundle / place)
    if hasattr(made.obj, "patch_id"):
        flow.write_json(bundle / place / "patch_metadata.json", made.obj.to_dict())
        (bundle / place / "patch.diff").write_text(made.obj.diff_text, encoding="utf-8")
    return place


def _pack_verdicts(
    run: Run, bundle: Path, verdicts: Items, judged: Artifact | None
) -> dict[str, Any]:
    if not verdicts:
        return {}
    alone = len(verdicts) == 1 and judged is None
    measured = {r.step_id: r.metrics.get("measurement_files") or {} for r in run.results}
    docs: dict[str, dict[str, Any]] = {}
    evidence: dict[str, dict[str, str]] = {}
    for tag, made in verdicts:
        doc = flow.read_json(made.path)
        if doc is None:
            raise flow.FlowError(f"The bundle cannot read the verdict file {made.path}.")
        docs[tag] = doc
        flow.write_json(bundle / ("verdict.json" if alone else f"verdicts/{tag}.json"), doc)
        for name, file in sorted(measured.get(made.step_id, {}).items()):
            place = f"evidence/{tag}/{Path(file).name}"
            (bundle / place).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, bundle / place)
            evidence.setdefault(tag, {})[name] = place
    if judged is None and not alone:
        flow.write_json(bundle / "verdict.json", {"verdicts": docs})
    paths = {t: "verdict.json" if alone else f"verdicts/{t}.json" for t in docs}
    facts: dict[str, Any] = {"has_verdict": True, "verdicts": paths}
    if evidence:
        facts["evidence_files"] = evidence
    if alone:
        only = next(iter(docs.values()))
        facts["verdict_summary"] = {
            k: v for k, v in only.items() if not isinstance(v, (Mapping, list))
        }
    return facts


def run_quantize(run: Run, step: StepSpec, out: Path) -> Outcome:
    source = run.weights_16bit(step)
    made, metrics = quantized(run, step, out, source, run.data_input(step, calibration=True))
    return Outcome([made], metrics, detail=f"{made.kind}:{made.path}")


def quantized(
    run: Run, step: StepSpec, out: Path, source: Artifact, data: str | None
) -> tuple[Artifact, dict[str, Any]]:
    o = step.options
    fmt = o.format
    if data and fmt == "torchao":
        raise flow.refusal(
            step, "cannot use calibration data with format: torchao.", "option_not_read"
        )
    said = {n: getattr(o, n) for n in o.model_fields_set - _FOR_THE_RULES}
    if fmt == "gguf":
        by_rows = o.trim_vocab is not None or o.calibration_mode != "full"
        options = {"format": "gguf", **said, "imatrix": o.imatrix or (None if by_rows else False)}
    elif fmt != "mlx":
        options = {"format": fmt, "scheme": o.scheme, **said}
    else:
        plain = o.q_mode == "affine" and o.mlx_method != "dynamic-quant"
        options = {
            "format": "mlx",
            "q_bits": 4 if plain else None,
            "dwq_cache_targets": False,
            **said,
        }
    if fmt in ("gguf", "vllm"):
        common.check_options(run, step, f"quantize_{fmt}", options, source)
    anyway = o.export_anyway or run.opts.export_anyway
    ctx = quantize.ExportContext(
        common.weights_folder(run, source, export_anyway=anyway),
        source.run_dir,
        rows=common.calibration_file(run, step, source, named=data),
        judged_later=any(s.kind == "eval_quantized" for s in run.later),
        export_anyway=anyway,
    )
    target = out / ("gguf" if fmt == "gguf" else "model")
    judged_on = run.data_file(o.eval_data or run.eval_data) if fmt == "gguf" else None
    made = quantize.run({**options, "eval_data": judged_on}, target, ctx=ctx)
    used = made.calibration_data
    metrics: dict[str, Any] = {
        "runtime": fmt,
        **made.settings,
        **({"calibration_data": used} if used else {}),
    }
    if fmt == "gguf":
        metrics["files"] = [str(file.path) for _, file, _ in made.files]
    trimmed = flow.read_json(target / "vocab_trim_meta.json")
    if trimmed:
        run.kept_token_ids = trimmed.pop("kept_token_ids", None)
        run.vocab_trim = metrics["vocab_trim"] = trimmed
    if made.ollama:
        metrics["ollama_models"] = list(made.ollama)
    return source.makes(fmt, made.path, source_16bit=source.ref, calibration=used), metrics
