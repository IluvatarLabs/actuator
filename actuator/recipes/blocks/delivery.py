"""Stage 7 delivery blocks: bundle packaging and export."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.audit.evidence import digest_file
from actuator.errors import ActuatorRefusal
from actuator.recipes.blocks._delivery_export import (
    _export_cartridge as _export_cartridge,
    _export_merged as _export_merged,
    _export_passthrough as _export_passthrough,
    _resolve_export_source as _resolve_export_source,
    _verify_export_source_artifact as _verify_export_source_artifact,
    run_export as run_export,
)
from actuator.recipes.pipeline.receipts import is_verified_unchanged_coopt_patch
from actuator.recipes.pipeline.runtime import _BARE_STEP_ARTIFACT_ORDER, StepRunState
from actuator.recipes.pipeline.types import (
    _SPECIALIST_BUNDLE_KINDS,
    FlowError,
    _write_json_atomic,
)
from actuator.recipes.stages import (
    StepSpec,
    acl_allows_target,
    parse_step_input_ref,
    validate_acl_scope,
)

_SUPPORTED_BUNDLE_KINDS = frozenset(
    {
        "adapter",
        "lora_gguf",
        "harness_patch",
        "verdict",
        "merged",
        "gguf",
        "vllm",
        "mlx",
        "torchao",
        "serving_kit",
        "decision_bundle",
        "router_bundle",
        "reward_head_bundle",
        "cartridge_bundle",
    }
)


def _sanitize_label(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw).strip()).strip("._-") or "item"


def _collect_bundle_inputs(state: StepRunState, step: StepSpec) -> dict[str, Any]:
    prev_ids = state.prev_step_ids()
    bag: dict[str, Any] = {
        "adapters": [],
        "lora_ggufs": [],
        "patches": [],
        "verdict_obj": None,
        "verdict_entries": [],
        "merged": [],
        "quantized": [],
        "serving_kits": [],
        "specialists": [],
        "scopes": [],
        "explicit_sp": False,
    }

    def _note(lbl: str, fid: str | None, p: Path | None, *, fail_closed: bool = False) -> None:
        sc = (
            state.step_acl_scopes.get(fid)
            if (fid and fid in state.step_acl_scopes)
            else state.read_artifact_acl(p)
        )
        if sc:
            bag["scopes"].append((lbl, sc))
        elif fail_closed:
            bag["scopes"].append((lbl, "restricted:unknown"))

    for in_k, ref in step.inputs.items():
        p = parse_step_input_ref(ref, known_step_ids=prev_ids)
        if p is None:
            raise FlowError(f"Step {step.id!r} (bundle) has invalid input {in_k!r}: {ref!r}.")
        kn = str(in_k).strip().lower().replace("-", "_")
        fid: str | None = None
        if p[0] == "step":
            _, fid, raw_a = p
            an = str(raw_a or "").strip().lower().replace("-", "_") or (
                kn
                if kn in _SUPPORTED_BUNDLE_KINDS
                else next(
                    (
                        c
                        for c in _BARE_STEP_ARTIFACT_ORDER
                        if (fid, c) in state.artifacts or (fid, c) in state.objects
                    ),
                    "",
                )
            )
            if not an:
                raise FlowError(
                    f"Step {step.id!r} (bundle) input {in_k!r} references unresolved step {fid!r}."
                )
            if an not in _SUPPORTED_BUNDLE_KINDS:
                raise ActuatorRefusal(
                    (
                        f"Step {step.id!r} (bundle) input {in_k!r} has unsupported artifact "
                        f"kind {an!r}."
                    ),
                    code="unsupported_bundle_artifact",
                    facts={"step_id": step.id, "input": in_k, "artifact_kind": an},
                )
            res_a = state.artifacts.get((fid, an))
            res_o = state.objects.get((fid, an))
            if res_a is None and res_o is None:
                if an == "harness_patch" and is_verified_unchanged_coopt_patch(state, ref):
                    bag["explicit_sp"] = True
                    continue
                raise FlowError(
                    (
                        f"Step {step.id!r} (bundle) input {in_k!r} references unresolved "
                        f"artifact {an!r} from {fid!r}."
                    )
                )
        else:
            lit = Path(p[1])
            det = state.detect_specialist_bundle_kind(lit)
            if det is not None and kn in (
                _SUPPORTED_BUNDLE_KINDS | {"model", "model_path", "bundle"}
            ):
                an = det
            elif kn in _SUPPORTED_BUNDLE_KINDS:
                an = kn
            elif kn in ("model", "model_path"):
                an = (
                    "adapter"
                    if (lit.is_dir() and (lit / "adapter_config.json").is_file())
                    else ("gguf" if lit.suffix.lower() == ".gguf" else "merged")
                )
            else:
                raise ActuatorRefusal(
                    (
                        f"Step {step.id!r} (bundle) literal input {in_k!r} has unsupported "
                        "artifact key."
                    ),
                    code="unsupported_bundle_artifact",
                    facts={"step_id": step.id, "input": in_k},
                )
            res_a = lit
            res_o = None
        _append_bundle_item(
            bag, step, in_k, _sanitize_label(fid or in_k), an, fid, res_a, res_o, _note
        )
    _apply_bundle_fallbacks(state, bag, _note)
    return bag


def _append_bundle_item(
    bag: dict[str, Any],
    step: StepSpec,
    in_k: str,
    tag: str,
    an: str,
    fid: str | None,
    res_a: Any,
    res_o: Any,
    note: Any,
) -> None:
    if an == "adapter":
        if res_a is None or not Path(res_a).is_dir():
            raise FlowError(
                f"Step {step.id!r} (bundle) adapter input resolved to non-directory {res_a!r}."
            )
        bag["adapters"].append((tag, Path(res_a)))
        note(f"adapter:{fid or res_a}", fid, Path(res_a))
    elif an == "lora_gguf":
        if res_a is None or not Path(res_a).is_file():
            raise FlowError(
                f"Step {step.id!r} (bundle) lora_gguf input resolved to non-file {res_a!r}."
            )
        bag["lora_ggufs"].append((tag, Path(res_a)))
        note(f"lora_gguf:{fid or res_a}", fid, Path(res_a))
    elif an == "harness_patch":
        cand = (
            res_o
            if hasattr(res_o, "patch_id")
            else (Path(res_a) if res_a is not None and Path(res_a).is_dir() else None)
        )
        if cand is None:
            raise FlowError(
                f"Step {step.id!r} (bundle) input {in_k!r} did not resolve to a harness_patch."
            )
        bag["patches"].append((tag, cand))
        note(
            f"harness_patch:{fid or in_k}",
            fid,
            Path(res_a) if (fid is None and res_a is not None) else None,
        )
    elif an == "verdict":
        _append_bundle_verdict(bag, step, in_k, tag, res_a, res_o)
    elif an == "merged":
        cp = Path(res_a) if res_a is not None else None
        if cp is None or not cp.is_dir():
            raise FlowError(f"Step {step.id!r} (bundle) merged input {cp!r} is not a directory.")
        if (cp / "adapter_config.json").is_file() and not (cp / "config.json").is_file():
            raise ActuatorRefusal(
                f"Step {step.id!r} (bundle) received unmerged adapter {cp} for 'merged' input.",
                code="compat_conflict",
            )
        bag["merged"].append((tag, cp))
        note(f"merged:{fid or cp}", fid, cp)
    elif an in ("gguf", "vllm", "mlx", "torchao"):
        if res_a is None or not Path(res_a).exists():
            raise FlowError(
                f"Step {step.id!r} (bundle) quantized ({an}) input {res_a!r} does not exist."
            )
        bag["quantized"].append((tag, Path(res_a), an))
        note(f"{an}:{fid or res_a}", fid, Path(res_a))
    elif an == "serving_kit":
        if res_a is None or not Path(res_a).is_dir():
            raise FlowError(f"Step {step.id!r} (bundle) serving_kit {res_a!r} is not a directory.")
        bag["serving_kits"].append((tag, Path(res_a)))
        note(f"serving_kit:{fid or res_a}", fid, Path(res_a))
    elif an in _SPECIALIST_BUNDLE_KINDS:
        bag["explicit_sp"] = True
        if res_a is None or not Path(res_a).is_dir():
            raise FlowError(
                f"Step {step.id!r} (bundle) specialist input {an!r} is not a directory: {res_a!r}."
            )
        bag["specialists"].append((tag, Path(res_a), an))
        note(f"{an}:{fid or res_a}", fid, Path(res_a), fail_closed=(fid is None))


def _append_bundle_verdict(
    bag: dict[str, Any], step: StepSpec, in_k: str, tag: str, res_a: Any, res_o: Any
) -> None:
    if hasattr(res_o, "primary_metric"):
        if bag["verdict_obj"] is None:
            bag["verdict_obj"] = res_o
        else:
            bag["verdict_entries"].append(
                (
                    tag,
                    dict(
                        res_o.to_dict()
                        if hasattr(res_o, "to_dict")
                        else {"verdict": str(getattr(res_o, "verdict", "unknown"))}
                    ),
                    {},
                )
            )
        return
    comps: dict[str, Path] = {}
    if isinstance(res_o, Mapping):
        mf = res_o.get("measurement_files")
        if isinstance(mf, Mapping):
            comps.update(
                {str(k): Path(str(v)) for k, v in mf.items() if v and Path(str(v)).is_file()}
            )
        qf = res_o.get("quantized_file")
        if qf and Path(str(qf)).is_file():
            comps.setdefault("quantized", Path(str(qf)))
    payload: dict[str, Any] | None = None
    if res_a is not None and Path(res_a).is_file():
        try:
            doc = json.loads(Path(res_a).read_text(encoding="utf-8"))
            if isinstance(doc, Mapping):
                payload = dict(doc)
        except (OSError, ValueError) as exc:
            raise FlowError(
                f"Step {step.id!r} (bundle) could not read verdict file {res_a}: {exc}"
            ) from exc
    elif isinstance(res_o, Mapping):
        payload = dict(res_o)
    if payload is None:
        raise FlowError(
            f"Step {step.id!r} (bundle) input {in_k!r} did not resolve to a valid verdict."
        )
    bag["verdict_entries"].append((tag, payload, comps))


def _apply_bundle_fallbacks(state: StepRunState, bag: dict[str, Any], note: Any) -> None:
    if bag["verdict_obj"] is None and not bag["verdict_entries"]:
        if state.latest_verdict is not None:
            bag["verdict_obj"] = state.latest_verdict
        elif (
            state.latest_eval_verdict_path is not None and state.latest_eval_verdict_path.is_file()
        ):
            try:
                doc = json.loads(state.latest_eval_verdict_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                doc = state.latest_eval_verdict_dict
            if isinstance(doc, Mapping):
                bag["verdict_entries"].append(
                    (
                        _sanitize_label(state.latest_eval_verdict_step_id or "eval"),
                        dict(doc),
                        dict(state.latest_eval_measurement_files),
                    )
                )
        elif state.latest_eval_verdict_dict is not None:
            bag["verdict_entries"].append(
                (
                    _sanitize_label(state.latest_eval_verdict_step_id or "eval"),
                    dict(state.latest_eval_verdict_dict),
                    dict(state.latest_eval_measurement_files),
                )
            )
    has_payload = (
        any(
            bag[k]
            for k in (
                "adapters",
                "lora_ggufs",
                "patches",
                "merged",
                "quantized",
                "serving_kits",
                "specialists",
            )
        )
        or bag["explicit_sp"]
    )
    if has_payload:
        return
    if (
        state.latest_harness_patch is not None
        and state.latest_model_artifact is None
        and state.latest_specialist_artifact is None
    ):
        bag["patches"].append(("latest", state.latest_harness_patch))
    elif (
        state.latest_specialist_artifact is not None
        and state.latest_specialist_artifact[0].is_dir()
    ):
        sp_p, sp_k = state.latest_specialist_artifact
        bag["specialists"].append(("latest", sp_p, sp_k))
        if state.latest_specialist_acl:
            bag["scopes"].append((sp_k, state.latest_specialist_acl))
        else:
            note(sp_k, None, sp_p, fail_closed=True)
    elif state.latest_model_artifact is not None and state.latest_model_artifact[0].exists():
        lm_p, lm_k = state.latest_model_artifact
        if lm_k == "adapter" and lm_p.is_dir():
            bag["adapters"].append(("latest", lm_p))
        elif lm_k == "lora_gguf" and lm_p.is_file():
            bag["lora_ggufs"].append(("latest", lm_p))
        elif lm_k == "merged" and lm_p.is_dir():
            bag["merged"].append(("latest", lm_p))
        elif lm_k in ("gguf", "vllm", "mlx", "torchao"):
            bag["quantized"].append(("latest", lm_p, lm_k))
        if state.latest_model_acl:
            bag["scopes"].append((lm_k, state.latest_model_acl))


def _verify_bundle_inputs_and_acls(step: StepSpec, bag: dict[str, Any], dest_acl: str) -> None:
    for _, sp_dir, sp_k in bag["specialists"]:
        if sp_k == "cartridge_bundle":
            from actuator.adapters.specialist.cartridge import verify_cartridge_bundle

            verify_cartridge_bundle(sp_dir)
        elif sp_k == "reward_head_bundle":
            from actuator.adapters.specialist.reward_head import verify_reward_head_bundle

            verify_reward_head_bundle(sp_dir)
        else:
            from actuator.adapters.specialist.policy import verify_bundle_manifest

            verify_bundle_manifest(sp_dir, expected_kind=sp_k.removesuffix("_bundle"))
    for _, sk_dir in bag["serving_kits"]:
        from actuator.kernels.serving_kit import verify_serving_kit

        ok, probs = verify_serving_kit(sk_dir)
        if not ok:
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} (bundle) serving_kit {sk_dir} failed verification: "
                    f"{'; '.join(probs)}"
                ),
                code="invalid_serving_kit",
                facts={"serving_kit": str(sk_dir), "problems": list(probs)},
            )
    for lbl, src_raw in bag["scopes"]:
        try:
            src = validate_acl_scope(src_raw)
        except ValueError:
            src = src_raw
        if not acl_allows_target(src, dest_acl):
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} (bundle, acl_scope={dest_acl!r}) cannot package {lbl} "
                    f"scoped to {src!r}."
                ),
                code="acl_scope_leak",
                facts={
                    "step_id": step.id,
                    "source": lbl,
                    "source_acl_scope": src,
                    "destination_acl_scope": dest_acl,
                },
            )


def _write_bundle_extras(
    state: StepRunState,
    bundle_dir: Path,
    bag: dict[str, Any],
    *,
    primary_patch: Any,
    needs_acl_override: bool,
    dest_acl: str,
) -> None:
    extra: dict[str, Any] = {"acl_scope": dest_acl} if needs_acl_override else {}
    used: set[str] = set()

    def _uniq(pref: str, fb: str, tag: str) -> str:
        if pref not in used:
            used.add(pref)
            return pref
        i = 1
        while (c := f"{fb}-{tag}" if i == 1 else f"{fb}-{tag}-{i}") in used:
            i += 1
        used.add(c)
        return c

    def _copy_dirs(items: list[tuple[str, Path]], single: str, pref: str) -> list[dict[str, str]]:
        res = []
        for tag, src in items:
            rel = _uniq(single if len(items) == 1 else f"{pref}-{tag}", pref, tag)
            shutil.copytree(src, bundle_dir / rel)
            res.append({"id": tag, "path": rel})
        return res

    if len(bag["patches"]) > 1 or (len(bag["patches"]) == 1 and primary_patch is None):
        from actuator.eval.harness_verdict import _copy_tree_contents

        hp = []
        for tag, item in bag["patches"]:
            rel = _uniq(
                "harness_patch" if len(bag["patches"]) == 1 else f"harness_patch-{tag}",
                "harness_patch",
                tag,
            )
            dst = bundle_dir / rel
            dst.mkdir(parents=True, exist_ok=True)
            if hasattr(item, "patch_id"):
                spd = Path(item.patch_dir).expanduser()
                if spd.is_dir():
                    _copy_tree_contents(spd, dst)
                _write_json_atomic(dst / "patch_metadata.json", item.to_dict())
                (dst / "patch.diff").write_text(item.diff_text, encoding="utf-8")
            elif isinstance(item, Path) and item.is_dir():
                _copy_tree_contents(item, dst)
            hp.append({"id": tag, "path": rel})
        extra.update(has_harness_patch=True, harness_patches=hp)
    if len(bag["adapters"]) > 1:
        extra.update(has_adapter=True, adapters=_copy_dirs(bag["adapters"], "adapter", "adapter"))
    if bag["lora_ggufs"]:
        lg_e = []
        for tag, src in bag["lora_ggufs"]:
            rel = _uniq(
                f"lora-gguf/{src.name}"
                if len(bag["lora_ggufs"]) == 1
                else f"lora-gguf/{tag}/{src.name}",
                f"lora-gguf/{tag}",
                src.stem,
            )
            (bundle_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, bundle_dir / rel)
            lg_e.append({"id": tag, "path": rel})
        extra.update(has_lora_gguf=True, lora_gguf_artifacts=lg_e)
    if bag["verdict_entries"]:
        _write_bundle_verdicts(bundle_dir, bag["verdict_entries"], bag["verdict_obj"], extra)
    if bag["merged"]:
        m_e = _copy_dirs(bag["merged"], "model", "model")
        extra.update(
            has_merged_model=True,
            model_kind="merged",
            **({"merged_models": m_e} if len(m_e) > 1 else {}),
        )
    if bag["quantized"]:
        counts = {
            qk: sum(1 for _, _, k in bag["quantized"] if k == qk) for _, _, qk in bag["quantized"]
        }
        q_e = []
        for tag, src, qk in bag["quantized"]:
            if src.is_dir():
                rel = _uniq(
                    f"quantized-{qk}" if counts[qk] == 1 else f"quantized-{qk}-{tag}",
                    f"quantized-{qk}",
                    tag,
                )
                shutil.copytree(src, bundle_dir / rel)
            else:
                rel = _uniq(
                    f"quantized/{src.name}" if counts[qk] == 1 else f"quantized/{tag}/{src.name}",
                    f"quantized/{tag}",
                    src.stem,
                )
                (bundle_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, bundle_dir / rel)
            q_e.append({"id": tag, "format": qk, "path": rel})
        extra.update(
            has_quantized_model=True,
            quantized_format=bag["quantized"][-1][2],
            quantized_artifacts=q_e,
        )
    if bag["serving_kits"]:
        sk_e = _copy_dirs(bag["serving_kits"], "serving_kit", "serving_kit")
        extra.update(has_serving_kit=True, **({"serving_kits": sk_e} if len(sk_e) > 1 else {}))
    if bag["specialists"]:
        counts = {
            sk: sum(1 for _, _, k in bag["specialists"] if k == sk)
            for _, _, sk in bag["specialists"]
        }
        sp_e = []
        for tag, src, sk in bag["specialists"]:
            rel = _uniq(sk if counts[sk] == 1 else f"{sk}-{tag}", sk, tag)
            state.copy_verified_specialist_bundle(src, bundle_dir / rel, sk)
            sp_e.append({"id": tag, "kind": sk, "path": rel})
        extra.update(
            specialist_kind=bag["specialists"][-1][2],
            specialist_bundles=sp_e,
            **(
                {"specialist_kinds": [k for _, _, k in bag["specialists"]]} if len(sp_e) > 1 else {}
            ),
        )
    if extra:
        mf_p = bundle_dir / "bundle_manifest.json"
        if mf_p.is_file():
            mf = json.loads(mf_p.read_text(encoding="utf-8"))
            digests = {
                fp.relative_to(bundle_dir).as_posix(): {
                    "sha256": digest_file(fp).removeprefix("sha256:"),
                    "bytes": fp.stat().st_size,
                }
                for fp in sorted(p for p in bundle_dir.rglob("*") if p.is_file() and p != mf_p)
            }
            mf.update(
                extra,
                files=digests,
                bundle_sha256=hashlib.sha256(
                    json.dumps(digests, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
            )
            _write_json_atomic(mf_p, mf)


def _write_bundle_verdicts(
    bundle_dir: Path, entries: list[Any], verdict_obj: Any, extra: dict[str, Any]
) -> None:
    packaged = {}
    ev_copied = {}
    for idx, (tag, payload, comps) in enumerate(entries):
        vk = tag if tag not in packaged else f"{tag}-{idx + 1}"
        v_rel = (
            "verdict.json" if (len(entries) == 1 and verdict_obj is None) else f"verdicts/{vk}.json"
        )
        _write_json_atomic(bundle_dir / v_rel, payload)
        packaged[vk] = v_rel
        if comps:
            ev = {}
            for ck, cp in sorted(comps.items()):
                if cp.is_file():
                    er = f"evidence/{vk}/{cp.name}"
                    (bundle_dir / er).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(cp, bundle_dir / er)
                    ev[ck] = er
            if ev:
                ev_copied[vk] = ev
    if len(entries) > 1 and verdict_obj is None:
        _write_json_atomic(
            bundle_dir / "verdict.json",
            {"verdicts": {k: pl for k, (_, pl, _) in zip(packaged, entries, strict=True)}},
        )
    extra.update(
        has_verdict=True, verdicts=packaged, **({"evidence_files": ev_copied} if ev_copied else {})
    )
    if len(entries) == 1:
        extra["verdict_summary"] = {
            k: v
            for k, v in entries[0][1].items()
            if k
            in (
                "kind",
                "verdict",
                "status",
                "runtime",
                "against",
                "reference_16bit",
                "behavioral_baseline",
                "strict_gate_passed",
                "passed",
                "schema",
            )
        }


def run_bundle(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.eval.harness_verdict import _ACL_SCOPE_RE, write_harness_bundle

    bag = _collect_bundle_inputs(state, step)
    dest_acl = validate_acl_scope(
        str(step.config.get("acl_scope") or state.pipeline.effective_acl_scope(step)).strip()
    )
    _verify_bundle_inputs_and_acls(step, bag, dest_acl)
    verifiers = (
        {}
        if step.config.get("include_verifiers_manifest") is False
        else {
            "pipeline_id": state.pipeline.run.id,
            "acl_scope": dest_acl,
            "split_digests": dict(state.split_digests),
            "test_reads": int(state.test_reads),
            **(
                {"hygiene": state.hygiene_report.to_dict()}
                if state.hygiene_report is not None
                else {}
            ),
        }
    )
    p_ad = bag["adapters"][0][1] if len(bag["adapters"]) == 1 else None
    p_patch = (
        bag["patches"][0][1]
        if (len(bag["patches"]) == 1 and hasattr(bag["patches"][0][1], "patch_id"))
        else None
    )
    reasoning = (
        (state.adapter_inputs_reasoning(step) or {"effort": None, "thinking": None})
        if bag["adapters"]
        else {"effort": None, "thinking": None}
    )
    state.trained_reasoning_by_step[step.id] = reasoning
    w_acl = (
        "org"
        if dest_acl == "org:public"
        else ("public" if dest_acl == "public:public" else dest_acl)
    )
    needs_ov = not bool(_ACL_SCOPE_RE.fullmatch(w_acl))
    b_dir = write_harness_bundle(
        step_dir,
        adapter_dir=p_ad,
        harness_patch=p_patch,
        verifiers_manifest=verifiers,
        verdict=bag["verdict_obj"],
        receipt_path=None,
        acl_scope="group:restricted" if needs_ov else w_acl,
        trained_reasoning=reasoning,
    )
    _write_bundle_extras(
        state, b_dir, bag, primary_patch=p_patch, needs_acl_override=needs_ov, dest_acl=dest_acl
    )
    state.artifacts[(step.id, "bundle")] = b_dir
    state.objects[(step.id, "bundle")] = b_dir
    state.step_acl_scopes[step.id] = dest_acl
    _norm_p = lambda p: (
        str(Path(p).expanduser().resolve()) if Path(p).expanduser().exists() else str(p)
    )
    state.complete_step(
        step,
        step_dir,
        artifact_kind="bundle",
        artifact_path=b_dir,
        metrics={
            "acl_scope": dest_acl,
            "delivered_models": sorted(
                {_norm_p(p) for _, p in (*bag["adapters"], *bag["merged"], *bag["lora_ggufs"])}
                | {_norm_p(p) for _, p, _ in bag["quantized"]}
            ),
            "delivered_patches": sorted(
                {
                    _norm_p(pd)
                    for _, it in bag["patches"]
                    if (pd := getattr(it, "patch_dir", it)) is not None
                }
            ),
        },
        detail=str(b_dir),
    )
