"""Stage 7 delivery block: export verification, merging, and passthrough packaging."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.blocks.quantize import run_stage5_quantize
from actuator.recipes.compat._artifacts import _select_bare_export_artifact
from actuator.recipes.pipeline.runtime import StepRunState
from actuator.recipes.pipeline.types import (
    _SPECIALIST_BUNDLE_KINDS,
    _STEP_FORMAT_TO_SEQ_KIND,
    EXPORT_ADAPTER_DIR,
    SCORED_EXPORT,
    ArtifactRecord,
    FlowError,
)
from actuator.recipes.stages import StepSpec, parse_step_input_ref


def _verify_export_source_artifact(
    src_path: Path, *, export_anyway: bool, allow_empty_stub: bool
) -> None:
    from actuator.actuators import quantize
    from actuator.actuators.export import ExportRefused, inspect_artifact
    from actuator.audit.receipt import read_receipt

    cand = src_path.expanduser().absolute()

    def _empty_stub(d: Path) -> bool:
        if not allow_empty_stub:
            return False
        rf = d / "receipt.json"
        if not rf.is_file():
            return False
        try:
            doc = json.loads(rf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(doc, Mapping) and not doc

    if cand.is_dir():
        if quantize.is_adapter(cand):
            if (
                not _empty_stub(cand.parent)
                and quantize.run_adapter(cand, export_anyway=export_anyway) is None
                and (cand.parent / "receipt.json").is_file()
            ):
                raise ActuatorRefusal(
                    f"{cand} receipt records no verified digest for {cand.name}.", code="refused"
                )
            return
        if (cand.parent / "receipt.json").is_file() and cand.name in (
            "export-native",
            SCORED_EXPORT,
        ):
            if not _empty_stub(cand.parent):
                quantize.run_export_with_state(cand, export_anyway=export_anyway)
            return
        if (cand / "receipt.json").is_file() and (
            (cand / "export-native").is_dir() or (cand / SCORED_EXPORT).is_dir()
        ):
            if not _empty_stub(cand):
                quantize.run_export_with_state(cand, export_anyway=export_anyway)
            return
        bp = quantize.held_back_by(cand)
        if bp is not None:
            quantize.refuse_held(bp, cand, export_anyway=export_anyway)
        return
    if cand.is_file():
        for rc in (cand.parent, cand.parent.parent):
            if not (rc / "receipt.json").is_file():
                continue
            if _empty_stub(rc):
                return
            exp_b = read_receipt(rc).get("export") or {}
            rec = quantize._retained_artifact_record(rc, cand, exp_b)
            if rec is not None:
                if bool(rec.get("held")) or bool(rec.get("blocked")) or bool(exp_b.get("blocked")):
                    quantize.refuse_held(rc, cand, export_anyway=export_anyway)
                try:
                    cur = inspect_artifact(cand).digest
                except ExportRefused as exc:
                    raise ActuatorRefusal(
                        f"{cand} cannot be identified ({exc}).", code="refused"
                    ) from exc
                recorded = rec.get("sha256") or rec.get("digest")
                if not isinstance(recorded, str) or recorded != cur:
                    raise ActuatorRefusal(
                        f"{cand} digest {cur} does not match receipt ({recorded!r}).",
                        code="refused",
                    )
                return
            if bool(exp_b.get("blocked")):
                quantize.refuse_held(rc, cand, export_anyway=export_anyway)
            return
        bp = quantize.held_back_by(cand)
        if bp is not None:
            quantize.refuse_held(bp, cand, export_anyway=export_anyway)


def _resolve_export_source(state: StepRunState, step: StepSpec) -> dict[str, Any]:
    from actuator.adapters.specialist.cartridge import (
        CARTRIDGE_CONFIG_FILENAME,
        CARTRIDGE_WEIGHTS_FILENAME,
    )

    def _is_cart(c: Path) -> bool:
        return c.is_dir() and (
            (c / CARTRIDGE_CONFIG_FILENAME).is_file() or (c / CARTRIDGE_WEIGHTS_FILENAME).is_file()
        )

    def _infer(c: Path) -> str:
        sp = state.detect_specialist_bundle_kind(c)
        if sp is not None:
            return sp
        if c.is_dir():
            return (
                "adapter"
                if (c / "adapter_config.json").is_file()
                else (
                    "merged"
                    if (c / "config.json").is_file()
                    else ("bundle" if (c / "bundle_manifest.json").is_file() else "adapter")
                )
            )
        return "gguf" if c.suffix.lower() == ".gguf" else "merged"

    if len(step.inputs) > 1:
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (export) accepts at most one input artifact; use `bundle` "
                "for multiple."
            ),
            code="unconsumed_step_input",
            facts={"step_id": step.id},
        )
    prev_ids = state.prev_step_ids()
    for in_k, ref in step.inputs.items():
        p = parse_step_input_ref(ref, known_step_ids=prev_ids)
        if p is None:
            raise FlowError(f"Step {step.id!r} (export) has invalid input {in_k!r}: {ref!r}.")
        if p[0] == "step":
            _, fid, ra = p
            norm = ra.lower().replace("-", "_") if ra else ""
            res_c = state.artifacts.get((fid, ra)) if ra else None
            rkind = ra
            if res_c is None and not norm:
                avail = {
                    str(ka).strip().lower().replace("-", "_"): ka
                    for (ks, ka) in state.artifacts
                    if ks == fid
                }
                sel = _select_bare_export_artifact(avail.keys())
                if sel and sel in avail:
                    res_c = state.artifacts[(fid, avail[sel])]
                    rkind = sel
            if res_c is None and norm in ("cartridge_bundle", "bundle"):
                res_c = state.artifacts.get((fid, "cartridge_bundle")) or state.artifacts.get(
                    (fid, "bundle")
                )
                rkind = (
                    "cartridge_bundle" if (fid, "cartridge_bundle") in state.artifacts else "bundle"
                )
            if res_c is None or not Path(res_c).exists():
                raise FlowError(
                    (
                        f"Step {step.id!r} (export) input {in_k!r} references missing step "
                        f"{fid!r} artifact {ra!r}."
                    )
                )
            rp = Path(res_c)
            is_c = (
                norm == "cartridge_bundle"
                or (fid, "cartridge_bundle") in state.artifacts
                or _is_cart(rp)
            )
            return {
                "path": rp,
                "kind": "cartridge_bundle" if is_c else rkind,
                "is_cart": is_c,
                "from_step": fid,
                "is_external": False,
            }
        lp = Path(p[1])
        if not lp.exists():
            raise FlowError(f"Step {step.id!r} (export) input {in_k!r} path does not exist: {lp}.")
        is_c = _is_cart(lp) or in_k.strip().lower() in ("cartridge", "cartridge_bundle")
        return {
            "path": lp,
            "kind": "cartridge_bundle" if is_c else _infer(lp),
            "is_cart": is_c,
            "from_step": None,
            "is_external": True,
        }
    raw_in = step.config.get("bundle") or step.config.get("input")
    if raw_in is not None:
        cp = Path(str(raw_in)).expanduser()
        if not cp.exists():
            raise FlowError(
                f"Step {step.id!r} (export) configured input path does not exist: {cp}."
            )
        det = state.detect_specialist_bundle_kind(cp)
        is_c = _is_cart(cp) or (
            step.config.get("bundle") is not None and det in (None, "cartridge_bundle")
        )
        return {
            "path": cp,
            "kind": "cartridge_bundle" if is_c else (det or _infer(cp)),
            "is_cart": is_c,
            "from_step": None,
            "is_external": True,
        }
    if (
        state.latest_model_artifact is None
        and state.latest_adapter_path is None
        and state.latest_cartridge_path is not None
    ):
        return {
            "path": state.latest_cartridge_path,
            "kind": "cartridge_bundle",
            "is_cart": True,
            "from_step": None,
            "is_external": False,
        }
    if state.latest_model_artifact is not None:
        return {
            "path": state.latest_model_artifact[0],
            "kind": state.latest_model_artifact[1],
            "is_cart": False,
            "from_step": None,
            "is_external": False,
        }
    if state.latest_specialist_artifact is not None:
        return {
            "path": state.latest_specialist_artifact[0],
            "kind": state.latest_specialist_artifact[1],
            "is_cart": False,
            "from_step": None,
            "is_external": False,
        }
    if state.latest_adapter_path is not None:
        return {
            "path": state.latest_adapter_path,
            "kind": "adapter",
            "is_cart": False,
            "from_step": None,
            "is_external": False,
        }
    raise FlowError(f"Step {step.id!r} (export) has no resolved input artifact to export.")


def _export_cartridge(
    state: StepRunState, step: StepSpec, step_dir: Path, src: Mapping[str, Any]
) -> None:
    from actuator.adapters.specialist.cartridge import (
        unsupported_cartridge_export_targets,
        verify_cartridge_bundle,
    )

    rec_m = step.recipe if isinstance(step.recipe, Mapping) else {}
    rec_e = rec_m.get("export") if isinstance(rec_m.get("export"), Mapping) else {}
    cfg_e = step.config.get("export") if isinstance(step.config.get("export"), Mapping) else {}
    bad = unsupported_cartridge_export_targets(
        step.config.get("format"),
        step.config.get("export_format"),
        step.config.get("export_mode"),
        cfg_e.get("format"),
        cfg_e.get("export_format"),
        cfg_e.get("export_mode"),
        rec_e.get("format"),
        rec_e.get("export_format"),
        rec_m.get("export_mode"),
        ollama=bool(step.config.get("ollama") or cfg_e.get("ollama") or rec_e.get("ollama")),
    )
    if bad:
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (export) cannot export a soft-prompt cartridge bundle to "
                f"{bad[0]!r}."
            ),
            code="cartridge_unsupported_target",
            facts={"step_id": step.id, "format": bad[0], "formats": bad},
        )
    cart_in = Path(src["path"])
    if not cart_in.is_dir():
        raise FlowError(f"Step {step.id!r} (export) cartridge input is not a directory: {cart_in}.")
    dst = step_dir / "cartridge_bundle"
    if cart_in.resolve() != dst.resolve():
        state.copy_verified_specialist_bundle(cart_in, dst, "cartridge_bundle")
    verify_cartridge_bundle(dst)
    rec = (
        None
        if src["is_external"]
        else state.pipeline_ctx.lookup_artifact(
            step_id=src["from_step"], kind="cartridge_bundle", path=cart_in
        )
    )
    acl = rec.acl_scope if rec is not None else state.read_artifact_acl(dst)
    state.record_specialist_artifact(
        step,
        dst,
        "cartridge_bundle",
        acl_scope=acl,
        originating_run_dir=rec.originating_run_dir
        if (rec and rec.originating_run_known)
        else None,
    )
    state.complete_step(step, step_dir, artifact_kind="cartridge_bundle", artifact_path=dst)


def run_export(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    src = _resolve_export_source(state, step)
    if src["is_cart"]:
        _export_cartridge(state, step, step_dir, src)
        return
    src_art = Path(src["path"])
    src_kind = str(src["kind"])
    if not src_art.exists():
        raise FlowError(f"Step {step.id!r} (export) has no resolved input artifact to export.")
    req_fmt = str(step.config.get("format") or "").strip().lower()
    if req_fmt not in ("", "passthrough", "adapter", "merged", "gguf", "vllm", "mlx", "torchao"):
        raise ActuatorRefusal(
            f"Step {step.id!r} (export) received unsupported format {req_fmt!r}.",
            code="export_unknown_format",
            facts={"step_id": step.id, "format": req_fmt},
        )
    if req_fmt in ("gguf", "vllm", "mlx", "torchao"):
        if src_kind != "merged":
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} (export, format={req_fmt!r}) requires 16-bit merged "
                    f"weights, got {src_kind!r}."
                ),
                code="unmerged_adapter_before_stage45"
                if src_kind == "adapter"
                else "compat_conflict",
            )
        rec = (
            None
            if src["is_external"]
            else state.pipeline_ctx.lookup_artifact(
                step_id=src["from_step"], kind="merged", path=src_art
            )
        )
        q_p, step_k, seq_k, q_meta, q_cal, q_run = run_stage5_quantize(
            state,
            step,
            step_dir,
            source_16bit=str(src_art),
            is_external=src["is_external"],
            source_record=rec,
            fmt_override=req_fmt,
        )
        state.record_quantized_artifact(
            step,
            q_p,
            step_k,
            runtime=req_fmt,
            seq_kind=seq_k,
            source_16bit=str(src_art),
            calibration_data=q_cal,
            training_run_dir=q_run,
        )
        state.complete_step(
            step,
            step_dir,
            artifact_kind=step_k,
            artifact_path=q_p,
            metrics=q_meta,
            detail=f"export:{step_k}",
        )
        return
    exp_any = bool(step.config.get("export_anyway", state.export_anyway))
    allow_stub = state.step_executor is not None and not src["is_external"]
    rec = (
        None
        if src["is_external"]
        else state.pipeline_ctx.lookup_artifact(
            step_id=src["from_step"], kind=src_kind, path=src_art
        )
    )
    origin = rec.originating_run_dir if (rec and rec.originating_run_known) else None
    if req_fmt == "merged":
        dst = _export_merged(
            state, step, step_dir, src, src_art, src_kind, rec, exp_any, allow_stub
        )
        acl = rec.acl_scope if rec is not None else state.read_artifact_acl(src_art)
        state.record_weight_artifact(step, dst, "merged", acl_scope=acl, training_run_dir=origin)
        art_k: Any = "merged"
    elif req_fmt == "adapter":
        if src_kind != "adapter":
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} (export, format='adapter') requires an upstream LoRA "
                    f"adapter, got {src_kind!r}."
                ),
                code="compat_conflict",
            )
        _verify_export_source_artifact(src_art, export_anyway=exp_any, allow_empty_stub=allow_stub)
        dst = step_dir / EXPORT_ADAPTER_DIR
        if src_art.resolve() != dst.resolve():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src_art, dst)
        acl = rec.acl_scope if rec is not None else state.read_artifact_acl(dst)
        state.record_weight_artifact(step, dst, "adapter", acl_scope=acl, training_run_dir=origin)
        art_k = "adapter"
    else:
        dst, art_k = _export_passthrough(
            state, step, step_dir, src_art, src_kind, rec, origin, exp_any, allow_stub
        )
    state.complete_step(
        step,
        step_dir,
        artifact_kind=art_k,
        artifact_path=dst,
        metrics={"format": req_fmt or "passthrough", "source_kind": src_kind},
    )


def _export_merged(
    state: StepRunState,
    step: StepSpec,
    step_dir: Path,
    src: Mapping[str, Any],
    src_art: Path,
    src_kind: str,
    rec: Any,
    exp_any: bool,
    allow_stub: bool,
) -> Path:
    from actuator.actuators import quantize

    is_ad = src_kind == "adapter" or (
        src_art.is_dir()
        and (src_art / "adapter_config.json").is_file()
        and not (src_art / "config.json").is_file()
    )
    merge_ad = src_art if is_ad else None
    if merge_ad is None and src_kind == "lora_gguf":
        if (
            rec is not None
            and rec.peft_adapter_path
            and (rec.peft_adapter_path / "adapter_config.json").is_file()
        ):
            merge_ad = rec.peft_adapter_path
        else:
            if (
                src["from_step"]
                and (pa := state.artifacts.get((src["from_step"], "adapter")))
                and (Path(pa) / "adapter_config.json").is_file()
            ):
                merge_ad = Path(pa)
            else:
                if src["is_external"] or rec is None:
                    sib = src_art.parent.parent / EXPORT_ADAPTER_DIR
                    if (sib.is_dir()) and ((sib / "adapter_config.json").is_file()):
                        merge_ad = sib
    if merge_ad is not None:
        if src_kind == "lora_gguf":
            _verify_export_source_artifact(
                src_art, export_anyway=exp_any, allow_empty_stub=allow_stub
            )
        _verify_export_source_artifact(merge_ad, export_anyway=exp_any, allow_empty_stub=allow_stub)
        checked = quantize.run_adapter(merge_ad, export_anyway=exp_any)
        run_d, cur_ad = (checked[0], checked[1]) if checked is not None else (None, merge_ad)
        return Path(quantize.merged(run_d, cur_ad, step_dir / "model"))
    if src_kind == "merged" and src_art.is_dir() and (src_art / "config.json").is_file():
        _verify_export_source_artifact(src_art, export_anyway=exp_any, allow_empty_stub=allow_stub)
        dst = step_dir / "export-native"
        if src_art.resolve() != dst.resolve():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src_art, dst)
        return dst
    raise ActuatorRefusal(
        (
            f"Step {step.id!r} (export, format='merged') cannot produce 16-bit weights from "
            f"{src_kind!r} ({src_art})."
        ),
        code="compat_conflict",
    )


def _export_passthrough(
    state: StepRunState,
    step: StepSpec,
    step_dir: Path,
    src_art: Path,
    src_kind: str,
    rec: Any,
    origin: Path | None,
    exp_any: bool,
    allow_stub: bool,
) -> tuple[Path, str]:
    eff_sp = (
        src_kind
        if src_kind in _SPECIALIST_BUNDLE_KINDS
        else state.detect_specialist_bundle_kind(src_art)
    )
    if eff_sp is not None:
        dst = step_dir / eff_sp
        if src_art.resolve() != dst.resolve():
            state.copy_verified_specialist_bundle(src_art, dst, eff_sp)
        acl = rec.acl_scope if rec is not None else state.read_artifact_acl(dst)
        state.record_specialist_artifact(
            step, dst, eff_sp, acl_scope=acl, originating_run_dir=origin
        )
        return dst, eff_sp
    _verify_export_source_artifact(src_art, export_anyway=exp_any, allow_empty_stub=allow_stub)
    dst = step_dir / (
        EXPORT_ADAPTER_DIR
        if src_kind == "adapter"
        else (
            "export-native"
            if src_kind == "merged"
            else (src_art.name if src_art.is_file() else f"export-{src_kind}")
        )
    )
    if src_art.is_dir():
        if src_art.resolve() != dst.resolve():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src_art, dst)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src_art.resolve() != dst.resolve():
            shutil.copy2(src_art, dst)
    acl = rec.acl_scope if rec is not None else state.read_artifact_acl(dst)
    peft_p = dst if src_kind == "adapter" else (rec.peft_adapter_path if rec is not None else None)
    state.artifacts[(step.id, src_kind)] = dst
    state.pipeline_ctx.register_artifact(
        ArtifactRecord(
            path=dst,
            kind=src_kind,
            step_id=step.id,
            originating_run_dir=origin,
            originating_run_known=True,
            peft_adapter_path=peft_p,
            source_reference_16bit=rec.source_reference_16bit if rec else None,
            calibration_data=rec.calibration_data if rec else None,
            quantized_fmt=rec.quantized_fmt
            if rec
            else (src_kind if src_kind in _STEP_FORMAT_TO_SEQ_KIND else None),
            quantized_runtime=rec.quantized_runtime
            if rec
            else (src_kind if src_kind in _STEP_FORMAT_TO_SEQ_KIND else None),
            quantized_seq_kind=rec.quantized_seq_kind
            if rec
            else _STEP_FORMAT_TO_SEQ_KIND.get(src_kind),
            acl_scope=acl,
        ),
        set_active=True,
    )
    if src_kind in ("adapter", "merged", "lora_gguf"):
        state.record_weight_artifact(
            step, dst, src_kind, acl_scope=acl, training_run_dir=origin, retained_peft=peft_p
        )
    elif src_kind in _STEP_FORMAT_TO_SEQ_KIND:
        state.latest_adapter_path = None
        state.latest_model_artifact = (dst, src_kind)
        if acl:
            state.latest_model_acl, state.latest_adapter_acl, state.step_acl_scopes[step.id] = (
                acl,
                None,
                acl,
            )
    return dst, src_kind
