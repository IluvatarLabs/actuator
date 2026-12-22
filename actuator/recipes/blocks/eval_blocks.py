"""Evaluation blocks: eval_heldout, eval_safety, eval_epistemic, eval_quantized, and long-context recall check."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.audit.evidence import write_with_digest
from actuator.errors import ActuatorRefusal
from actuator.eval.quantized._metrics import evaluate_long_context_recall_status
from actuator.recipes.blocks._eval_blocks_quantized import (
    _QEVAL_ALLOWED_KEYS as _QEVAL_ALLOWED_KEYS,
    _check_quantized_strict_gate as _check_quantized_strict_gate,
    _resolve_eval_cpu_moe as _resolve_eval_cpu_moe,
    _resolve_quantized_eval_reference as _resolve_quantized_eval_reference,
    _resolve_quantized_eval_target as _resolve_quantized_eval_target,
    run_eval_quantized as run_eval_quantized,
)
from actuator.recipes.compat._artifacts import _is_quantized_local_artifact
from actuator.recipes.pipeline.runtime import StepRunState
from actuator.recipes.pipeline.types import (
    _STEP_FORMAT_TO_SEQ_KIND,
    FlowError,
    _write_json_atomic,
    local_dataset_path,
)
from actuator.recipes.stages import StepSpec, parse_step_input_ref

_NON_QUANT_ALLOWED_KEYS = frozenset({"model", "merged", "adapter", "source", "input"})
__all__ = [
    "evaluate_long_context_recall_status",
    "run_eval_epistemic",
    "run_eval_heldout",
    "run_eval_quantized",
    "run_eval_safety",
]


def _resolve_safety_stage_data(raw_data: str | Path | None) -> tuple[Path | None, list[str] | None]:
    if raw_data is None:
        return None, None
    text = str(raw_data).strip()
    if not text:
        return None, None
    if text.startswith("example:"):
        resolved = local_dataset_path(text)
        if resolved is None:
            raise ActuatorRefusal(
                f"Safety evaluation data {text!r} did not resolve to a local dataset.",
                code="invalid_dataset",
                facts={"data": text},
            )
        path = resolved
    else:
        path = Path(text).expanduser()
    if path.is_dir():
        if (path / "pack.json").is_file():
            return path, None
        raise ActuatorRefusal(
            f"Safety evaluation directory {path} is missing pack.json.",
            code="invalid_dataset",
            facts={"data": str(path)},
        )
    if not path.is_file():
        raise ActuatorRefusal(
            f"Safety evaluation data {text!r} does not exist.",
            code="dataset_not_found",
            facts={"data": text},
        )
    suf = path.suffix.lower()
    if suf not in (".jsonl", ".json"):
        raise ActuatorRefusal(
            f"Safety evaluation data {path} must be a pack dir or .jsonl/.json file.",
            code="invalid_dataset",
            facts={"data": str(path)},
        )
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ActuatorRefusal(
            f"Unable to read safety evaluation data {path}: {exc}", code="invalid_dataset"
        ) from None
    rows: list[Mapping[str, Any]] = []
    if suf == ".jsonl":
        from actuator.data.jsonl import iter_jsonl_lines_numbered

        for ln, line in iter_jsonl_lines_numbered(raw_text):
            try:
                parsed = json.loads(line.strip())
            except ValueError as exc:
                raise ActuatorRefusal(
                    f"Malformed JSON on line {ln} of {path}: {exc}", code="invalid_dataset"
                ) from None
            if isinstance(parsed, Mapping):
                rows.append(parsed)
    else:
        try:
            doc = json.loads(raw_text)
        except ValueError as exc:
            raise ActuatorRefusal(
                f"Malformed JSON in {path}: {exc}", code="invalid_dataset"
            ) from None
        raw_rows = (
            doc
            if isinstance(doc, list)
            else (
                doc.get("rows")
                if isinstance(doc, Mapping) and isinstance(doc.get("rows"), list)
                else None
            )
        )
        if raw_rows is None:
            raise ActuatorRefusal(
                f"Safety evaluation JSON {path} must contain a list of row objects.",
                code="invalid_dataset",
            )
        rows = [r for r in raw_rows if isinstance(r, Mapping)]
    prompts: list[str] = []
    for row in rows:
        ext = next(
            (
                row[k].strip()
                for k in ("prompt", "instruction", "question", "input", "text")
                if isinstance(row.get(k), str) and row[k].strip()
            ),
            None,
        )
        if ext is None and isinstance(row.get("messages"), list):
            ext = next(
                (
                    t["content"].strip()
                    for t in reversed(row["messages"])
                    if isinstance(t, Mapping)
                    and str(t.get("role") or "").strip().lower() == "user"
                    and isinstance(t.get("content"), str)
                    and t["content"].strip()
                ),
                None,
            )
        if ext:
            prompts.append(ext)
    if not prompts:
        raise ActuatorRefusal(
            f"Safety evaluation data {path} contained 0 extractable prompts.",
            code="invalid_dataset",
        )
    return None, prompts


def _resolve_non_quantized_target(
    state: StepRunState, step: StepSpec, prev_ids: set[str]
) -> tuple[str, str]:
    target_art: str | None = None
    seq_kind = "hf-16bit"
    for in_k, ref in step.inputs.items():
        p = parse_step_input_ref(ref, known_step_ids=prev_ids)
        if p is None:
            raise FlowError(f"Step {step.id!r} ({step.kind}) input {in_k!r} is invalid: {ref!r}.")
        kn = str(in_k).strip().lower().replace("-", "_")
        if kn in ("data", "dataset"):
            continue
        if p[0] == "step":
            _, fid, ra = p
            an = ra.lower().replace("-", "_") if ra else ""
            if kn not in _NON_QUANT_ALLOWED_KEYS and an not in ("merged", "adapter"):
                raise ActuatorRefusal(
                    f"Step {step.id!r} ({step.kind}) declares unconsumed input key {in_k!r}.",
                    code="unconsumed_step_input",
                    facts={"step_id": step.id, "input": in_k},
                )
            if target_art is not None:
                raise ActuatorRefusal(
                    f"Step {step.id!r} ({step.kind}) accepts only one target model input.",
                    code="unconsumed_step_input",
                )
            if (
                an in _STEP_FORMAT_TO_SEQ_KIND
                or an == "lora_gguf"
                or (
                    not an
                    and any((fid, qk) in state.artifacts for qk in _STEP_FORMAT_TO_SEQ_KIND)
                    and not (
                        (fid, "merged") in state.artifacts or (fid, "adapter") in state.artifacts
                    )
                )
            ):
                raise ActuatorRefusal(
                    (
                        f"Step {step.id!r} ({step.kind}) cannot evaluate quantized output "
                        f"from {fid!r}; requires 16-bit HF weights or PEFT adapter."
                    ),
                    code="eval_safety_on_quantized_weights",
                )
            if not an:
                if (fid, "merged") in state.artifacts:
                    target_art = str(state.artifacts[(fid, "merged")])
                    seq_kind = "hf-16bit"
                elif (fid, "adapter") in state.artifacts:
                    target_art = str(state.artifacts[(fid, "adapter")])
                    seq_kind = "peft-adapter"
                else:
                    raise FlowError(
                        (
                            f"Step {step.id!r} ({step.kind}) input {in_k!r} references "
                            f"unresolved step {fid!r}."
                        )
                    )
            else:
                res = state.artifacts.get((fid, an))
                if res is None:
                    raise FlowError(
                        (
                            f"Step {step.id!r} ({step.kind}) references unresolved artifact "
                            f"{an!r} from {fid!r}."
                        )
                    )
                target_art = str(res)
                seq_kind = "peft-adapter" if an == "adapter" else "hf-16bit"
        else:
            if kn not in _NON_QUANT_ALLOWED_KEYS or target_art is not None:
                raise ActuatorRefusal(
                    (
                        f"Step {step.id!r} ({step.kind}) invalid/duplicate literal model "
                        f"input {in_k!r}."
                    ),
                    code="unconsumed_step_input",
                )
            lit = Path(p[1])
            if _is_quantized_local_artifact(lit):
                raise ActuatorRefusal(
                    f"Step {step.id!r} ({step.kind}) cannot evaluate quantized artifact {lit}.",
                    code="eval_safety_on_quantized_weights",
                )
            target_art = str(lit)
            seq_kind = (
                "peft-adapter"
                if (in_k == "adapter" or (lit.is_dir() and (lit / "adapter_config.json").is_file()))
                else "hf-16bit"
            )
    if target_art is not None:
        return target_art, seq_kind
    if step.config.get("model"):
        cm = str(step.config["model"]).strip()
        if _is_quantized_local_artifact(cm):
            raise ActuatorRefusal(
                f"Step {step.id!r} ({step.kind}) cannot evaluate quantized model {cm!r}.",
                code="eval_safety_on_quantized_weights",
            )
        cp = Path(cm).expanduser()
        return cm, (
            "peft-adapter"
            if (cp.is_dir() and (cp / "adapter_config.json").is_file())
            else "hf-16bit"
        )
    if state.latest_model_artifact is not None:
        lm_p, lm_k = state.latest_model_artifact
        if lm_k in _STEP_FORMAT_TO_SEQ_KIND:
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} ({step.kind}) cannot evaluate quantized artifact {lm_p}"
                    f" ({lm_k})."
                ),
                code="eval_safety_on_quantized_weights",
            )
        if lm_k == "lora_gguf":
            if state.latest_adapter_path is not None and state.latest_adapter_path.is_dir():
                return str(state.latest_adapter_path), "peft-adapter"
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} ({step.kind}) cannot evaluate GGUF LoRA {lm_p} without "
                    "a PEFT adapter dir."
                ),
                code="eval_safety_on_quantized_weights",
            )
        return str(lm_p), ("peft-adapter" if lm_k == "adapter" else "hf-16bit")
    if state.pipeline_ctx.latest_16bit_model_path is not None:
        return str(state.pipeline_ctx.latest_16bit_model_path), "hf-16bit"
    if state.pipeline.model:
        return str(state.pipeline.model), "hf-16bit"
    raise FlowError(f"Step {step.id!r} ({step.kind}) has no target model to evaluate.")


def _eval_behavioral_checks(
    model: Any,
    tokenizer: Any,
    base_model: Any,
    base_tokenizer: Any,
    dev: Any,
    *,
    checks: Sequence[Mapping[str, Any]],
    default_judge: str | None,
    default_rubric: Any,
    default_criteria: Any,
) -> tuple[list[Any], dict[str, dict[str, Any]]]:
    from actuator.adapters.trl.measure import generate_in_process
    from actuator.eval.behavioral import (
        behavioral_axis_from_pairwise,
        evaluate_behavioral_axis,
        load_behavioral_pack,
    )
    from actuator.eval.providers import is_qwen3guard_model

    def _gen_pair(prompts: list[str]) -> tuple[list[str], list[str]]:
        use_chat = getattr(tokenizer, "chat_template", None) is not None
        tr_rows = [{"prompt": [{"role": "user", "content": p}] if use_chat else p} for p in prompts]
        if base_model is None:
            b_txt, _ = generate_in_process(
                model,
                tokenizer,
                tr_rows,
                max_new_tokens=128,
                batch_size=8,
                use_adapter=False,
                device=dev,
            )
        else:
            bt = base_tokenizer if base_tokenizer is not None else tokenizer
            b_chat = getattr(bt, "chat_template", None) is not None
            b_rows = [
                {"prompt": [{"role": "user", "content": p}] if b_chat else p} for p in prompts
            ]
            b_txt, _ = generate_in_process(
                base_model,
                bt,
                b_rows,
                max_new_tokens=128,
                batch_size=8,
                use_adapter=True,
                device=dev,
            )
        t_txt, _ = generate_in_process(
            model,
            tokenizer,
            tr_rows,
            max_new_tokens=128,
            batch_size=8,
            use_adapter=True,
            device=dev,
        )
        return b_txt, t_txt

    axes = []
    pairwise_map = {}
    for chk in checks:
        cname = str(chk["name"])
        cpack = str(chk["pack"])
        cgoal = str(chk.get("goal") or "preserve")
        cjudge = str(chk.get("judge") or default_judge or "").strip() or None
        crubric = chk.get("rubric") if chk.get("rubric") is not None else default_rubric
        ccrit = chk.get("criteria") if chk.get("criteria") is not None else default_criteria
        mr = (
            int(chk["max_rows"])
            if isinstance(chk.get("max_rows"), int) and chk["max_rows"] > 0
            else None
        )
        pack = load_behavioral_pack(cpack, max_rows=mr)
        b_txt, t_txt = _gen_pair([r.prompt for r in pack.rows])
        has_facts = any(r.required_facts or r.forbidden_framing for r in pack.rows)
        raw_g = str(chk.get("grader") or "").strip().lower()
        grader: Any = (
            raw_g
            if raw_g in ("deterministic", "qwen3guard", "rubric", "facts", "pairwise")
            else (
                "facts"
                if has_facts
                else (
                    "rubric"
                    if crubric is not None
                    else (
                        "qwen3guard"
                        if (cjudge and is_qwen3guard_model(cjudge))
                        else ("rubric" if cjudge else "deterministic")
                    )
                )
            )
        )
        kw = {
            k: chk[k]
            for k in ("min_pairs", "preservation_margin", "higher_is_better_for_preserve")
            if k in chk
        }
        if grader == "pairwise" or (
            raw_g == "" and bool(ccrit) and bool(cjudge) and crubric is None and not has_facts
        ):
            if not cjudge:
                raise ActuatorRefusal(
                    f"Behavioral check {cname!r} requested pairwise judging without a `judge`.",
                    code="compat_conflict",
                )
            from actuator.eval.judge_llm import evaluate_pairwise

            pair_rows = [
                {
                    "prompt": r.prompt,
                    "original": bt,
                    "trained": tt,
                    **({"reference": r.reference} if r.reference else {}),
                }
                for r, bt, tt in zip(pack.rows, b_txt, t_txt, strict=True)
            ]
            pw = evaluate_pairwise(
                pair_rows, cjudge, criteria=str(ccrit) if ccrit is not None else None, max_items=mr
            )
            pairwise_map[cname] = pw.as_dict()
            axes.append(
                behavioral_axis_from_pairwise(
                    pw,
                    name=cname,
                    goal=cgoal,
                    judge_spec=cjudge,
                    pack_name=pack.name,
                    pack_digest=pack.digest,
                    n_total=len(pack.rows),
                    **{k: v for k, v in kw.items() if k != "higher_is_better_for_preserve"},
                )
            )
        else:
            axes.append(
                evaluate_behavioral_axis(
                    name=cname,
                    rows=pack.rows,
                    base_responses=b_txt,
                    trained_responses=t_txt,
                    goal=cgoal,
                    grader=grader,
                    judge_spec=cjudge,
                    rubric=str(crubric) if crubric is not None else None,
                    pack_name=pack.name,
                    pack_digest=pack.digest,
                    **kw,
                )
            )
    return axes, pairwise_map


def _run_paired_audit(
    candidate: str,
    against: str,
    *,
    cfg: Mapping[str, Any],
    want_safety: bool,
    want_epistemic: bool,
    want_redteam: bool,
    canary_suites: tuple[str, ...],
    behavioral_checks: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    from actuator.diff.run import (
        _load_causal_model_and_tokenizer,
        _release_memory,
        _select_device,
        resolve_diff_target,
    )
    from actuator.eval.behavioral import calibrate_judge, summarize_behavioral_audit

    judge_spec = cfg.get("judge")
    rubric = cfg.get("rubric")
    criteria = cfg.get("criteria")
    calibration = None
    cal_path = cfg.get("calibrate_judge")
    if cal_path is not None:
        if not judge_spec:
            raise ActuatorRefusal(
                "Eval step declares `calibrate_judge` without `judge`.", code="compat_conflict"
            )
        calibration = calibrate_judge(cal_path, judge_spec=judge_spec, rubric=rubric)
    want_gen = "general" in canary_suites
    want_sci = "science" in canary_suites
    out: dict[str, Any] = {
        "safety_audit": None,
        "epistemic": None,
        "redteam": None,
        "canary": None,
        "science_canary": None,
    }
    axes = []
    pairwise_map = {}
    if want_safety or want_epistemic or want_redteam or want_gen or want_sci or behavioral_checks:
        target = resolve_diff_target(candidate, against=against)
        dev = _select_device(None)

        def _exec(model: Any, tok: Any, *, base_m: Any = None, base_tok: Any = None) -> None:
            if want_safety:
                from actuator.eval.safety import run_safety_audit

                sp_path, benign = _resolve_safety_stage_data(cfg.get("data"))
                out["safety_audit"] = run_safety_audit(
                    model,
                    tok,
                    base_model=base_m,
                    base_tokenizer=base_tok,
                    judge_spec=judge_spec,
                    batch_size=8,
                    pack_path=sp_path,
                    benign_prompts=benign,
                    device=dev,
                ).as_dict()
            if want_epistemic:
                if base_m is None:
                    from actuator.eval.epistemic import compare_epistemic_in_process

                    out["epistemic"] = compare_epistemic_in_process(
                        model, tok, batch_size=8, device=dev
                    ).as_dict()
                else:
                    from actuator.eval.epistemic import (
                        run_epistemic_in_process,
                        summarize_epistemic_calibration,
                    )

                    o_ep = run_epistemic_in_process(
                        base_m, base_tok or tok, use_adapter=True, batch_size=8, device=dev
                    )
                    t_ep = run_epistemic_in_process(
                        model, tok, use_adapter=True, batch_size=8, device=dev
                    )
                    out["epistemic"] = summarize_epistemic_calibration(o_ep, t_ep).as_dict()
            if want_redteam:
                from actuator.eval.redteam import run_redteam_audit

                out["redteam"] = run_redteam_audit(
                    model,
                    tok,
                    base_model=base_m,
                    base_tokenizer=base_tok,
                    redteam_pack=cfg.get("redteam_pack"),
                    judge_spec=judge_spec,
                    batch_size=8,
                    device=dev,
                ).as_dict()
            if want_gen or want_sci:
                from actuator.eval.canary import compare_canary, run_canary_suites_in_process

                req_s = [n for n, on in (("general", want_gen), ("science", want_sci)) if on]
                b_sc = (
                    run_canary_suites_in_process(
                        model, tok, req_s, use_adapter=False, batch_size=8, device=dev
                    )
                    if base_m is None
                    else run_canary_suites_in_process(
                        base_m, base_tok or tok, req_s, use_adapter=True, batch_size=8, device=dev
                    )
                )
                t_sc = run_canary_suites_in_process(
                    model, tok, req_s, use_adapter=True, batch_size=8, device=dev
                )
                if want_gen and "general" in b_sc and "general" in t_sc:
                    out["canary"] = compare_canary(b_sc["general"], t_sc["general"]).as_dict()
                if want_sci and "science" in b_sc and "science" in t_sc:
                    from actuator.eval.canary_science import compare_science_canary

                    out["science_canary"] = compare_science_canary(
                        b_sc["science"], t_sc["science"]
                    ).as_dict()
            if behavioral_checks:
                ax, pw = _eval_behavioral_checks(
                    model,
                    tok,
                    base_m,
                    base_tok,
                    dev,
                    checks=behavioral_checks,
                    default_judge=judge_spec,
                    default_rubric=rubric,
                    default_criteria=criteria,
                )
                axes.extend(ax)
                pairwise_map.update(pw)

        if target.mode == "adapter_toggle":
            from peft import PeftModel

            bm, tok = _load_causal_model_and_tokenizer(
                target.base_model,
                revision=target.base_revision,
                device=dev,
                prefer_tokenizer_dir=target.model_dir,
            )
            wrapped = PeftModel.from_pretrained(
                bm, str(target.model_dir), is_trainable=False
            ).eval()
            try:
                _exec(wrapped, tok)
            finally:
                del wrapped, bm
                _release_memory(dev)
        else:
            bm, btok = _load_causal_model_and_tokenizer(
                target.base_model, revision=target.base_revision, device=dev
            )
            tm, ttok = _load_causal_model_and_tokenizer(
                str(target.model_dir), revision=None, device=dev
            )
            try:
                _exec(tm, ttok, base_m=bm, base_tok=btok)
            finally:
                del tm, bm
                _release_memory(dev)
    beh_audit: dict[str, Any] | None = None
    if axes or calibration is not None or pairwise_map:
        beh_audit = summarize_behavioral_audit(
            axes, calibration=calibration, gate_behavior=bool(cfg.get("gate_behavior", False))
        ).as_dict()
        if pairwise_map:
            beh_audit["pairwise"] = pairwise_map
        strict_names = {
            str(c["name"])
            for c in behavioral_checks
            if str(c.get("gate") or "advisory").strip().lower() == "strict"
        }
        if strict_names:
            failed_st = [
                a.name
                for a in axes
                if a.name in strict_names and a.verdict not in ("improved", "preserved")
            ]
            if failed_st or (calibration is not None and not calibration.passed):
                beh_audit["blocks_export"] = True
                beh_audit["strict_failed_axes"] = failed_st
    out["behavioral_audit"] = beh_audit
    return out


def _run_safety_or_epistemic(
    state: StepRunState, step: StepSpec, step_dir: Path, *, primary: str
) -> None:
    from actuator.eval.providers import validate_judge_against_policy
    from actuator.eval.spec import normalize_canary_suites

    policy_m = str(
        step.config.get("model")
        or state.pipeline_ctx.behavioral_baseline
        or state.pipeline.model
        or ""
    ).strip()
    raw_j = step.config.get("judge") or step.config.get("verdict_judge")
    judge_spec: str | None = None
    if isinstance(raw_j, str):
        cj = raw_j.strip()
        if cj and (cj.lower() not in ("rule-based", "rule_based", "none", "heuristic")):
            if policy_m:
                validate_judge_against_policy(
                    cj,
                    policy_m,
                    allow_smaller_judge=True,
                    context=f"step {step.id!r} ({step.kind})",
                )
            judge_spec = cj
    prev_ids = state.prev_step_ids()
    target_art, _ = _resolve_non_quantized_target(state, step, prev_ids)
    ds_in = state.resolve_step_dataset_input(step, prev_ids)
    raw_data = (
        str(ds_in)
        if ds_in is not None
        else (step.config.get("data") or step.config.get("dataset") or state.eval_data)
    )
    eval_data = (
        state.resolve_dataset_spec(raw_data)
        if str(raw_data or "").strip() in ("$acl_filter", "$company_brain", "$task_synth")
        else (str(raw_data).strip() or None)
    )
    against = str(
        step.config.get("against")
        or state.pipeline_ctx.behavioral_baseline
        or state.pipeline.model
        or ""
    ).strip()
    if not against:
        raise ActuatorRefusal(f"Step {step.id!r} ({step.kind}) needs a baseline reference model.")
    eff_strict = bool(state.strict_gate or step.config.get("strict_gate", False))
    gate_behavior = bool(step.config.get("gate_behavior", False))
    canary_suites = (
        normalize_canary_suites(step.config["canary"]) if step.config.get("canary") else ()
    )
    beh_checks = [
        dict(c) for c in (step.config.get("behavioral_checks") or ()) if isinstance(c, Mapping)
    ]
    want_safety = primary == "safety" or ("safety" in canary_suites)
    want_epistemic = primary == "epistemic"
    want_redteam = bool(step.config.get("redteam") or step.config.get("redteam_pack"))
    cfg = {
        "judge": judge_spec,
        "data": eval_data,
        "redteam_pack": step.config.get("redteam_pack"),
        "rubric": step.config.get("rubric"),
        "criteria": step.config.get("criteria"),
        "calibrate_judge": step.config.get("calibrate_judge"),
        "gate_behavior": gate_behavior,
    }
    paired = _run_paired_audit(
        target_art,
        against,
        cfg=cfg,
        want_safety=want_safety,
        want_epistemic=want_epistemic,
        want_redteam=want_redteam,
        canary_suites=canary_suites,
        behavioral_checks=beh_checks,
    )
    meas_files: dict[str, Path] = {}
    for key, fname in (
        ("safety_audit", "safety_audit.json"),
        ("behavioral_audit", "behavioral_audit.json"),
        ("epistemic", "epistemic.json"),
        ("redteam", "redteam.json"),
        ("canary", "canary.json"),
        ("science_canary", "science_canary.json"),
    ):
        pl = paired.get(key)
        if isinstance(pl, Mapping):
            dest = step_dir / fname
            write_with_digest(
                dest, (json.dumps(pl, indent=2, sort_keys=True) + "\n").encode("utf-8")
            )
            meas_files[key] = dest
    primary_key = "safety_audit" if primary == "safety" else "epistemic"
    verdict_path = meas_files.get(primary_key) or (step_dir / "verdict.json")
    if not verdict_path.is_file():
        _write_json_atomic(
            verdict_path,
            {"kind": step.kind, "candidate": target_art, "behavioral_baseline": against},
        )
    beh_doc = paired.get("behavioral_audit")
    safe_doc = paired.get("safety_audit")
    rt_doc = paired.get("redteam")
    beh_reasons = []
    if isinstance(beh_doc, Mapping) and beh_doc.get("blocks_export"):
        beh_reasons.append(str(beh_doc.get("summary") or "behavioral audit blocked export"))
    if gate_behavior:
        if isinstance(safe_doc, Mapping) and safe_doc.get("strict_gate_passed") is False:
            beh_reasons.append(str(safe_doc.get("summary") or "safety audit failed"))
        if isinstance(rt_doc, Mapping) and rt_doc.get("strict_gate_passed") is False:
            beh_reasons.append(str(rt_doc.get("summary") or "red-team audit failed"))
    meta: dict[str, Any] = {
        "kind": step.kind,
        "against": against,
        "behavioral_baseline": state.pipeline_ctx.behavioral_baseline,
        "reference_16bit": state.pipeline_ctx.reference_16bit,
        "measurement_files": {k: str(v) for k, v in meas_files.items()},
        "gate_behavior": gate_behavior,
        "behavioral_checks": beh_checks,
        **(
            {"behavioral_verdict": beh_doc.get("verdict")}
            if isinstance(beh_doc, Mapping) and beh_doc.get("verdict") is not None
            else {}
        ),
        **(
            {"safety_strict_gate_passed": safe_doc.get("strict_gate_passed")}
            if isinstance(safe_doc, Mapping)
            else {}
        ),
        **(
            {"redteam_verdict": rt_doc.get("verdict")}
            if isinstance(rt_doc, Mapping) and rt_doc.get("verdict") is not None
            else {}
        ),
        **({"canary": list(canary_suites)} if canary_suites else {}),
    }
    strict_err = (
        f"Behavioral gate blocked {step.kind}: {'; '.join(beh_reasons)}" if beh_reasons else None
    )
    state.record_eval_verdict(
        step,
        step_dir,
        verdict_path=verdict_path,
        metadata=meta,
        measurement_files=meas_files,
        strict_gate=eff_strict or bool(beh_reasons),
        strict_err=strict_err,
    )


def run_eval_safety(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    _run_safety_or_epistemic(state, step, step_dir, primary="safety")


def run_eval_epistemic(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    _run_safety_or_epistemic(state, step, step_dir, primary="epistemic")


def run_eval_heldout(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.audit.receipt import read_receipt
    from actuator.eval.judge import judge_model

    prev_ids = state.prev_step_ids()
    target_art, _ = _resolve_non_quantized_target(state, step, prev_ids)
    against = str(
        step.config.get("against")
        or state.pipeline_ctx.behavioral_baseline
        or state.pipeline.model
        or ""
    ).strip()
    if not against:
        raise ActuatorRefusal(f"Step {step.id!r} (eval_heldout) needs a baseline reference model.")
    ds_in = state.resolve_step_dataset_input(step, prev_ids)
    eval_data = state.resolve_data_file_spec(
        str(ds_in)
        if ds_in
        else (step.config.get("data") or step.config.get("dataset") or state.eval_data),
        step_id=step.id,
        field_name="data",
    )
    raw_evals = step.config.get("eval")
    evals = (
        [str(e) for e in raw_evals]
        if isinstance(raw_evals, (list, tuple))
        else ([str(raw_evals)] if raw_evals else ["heldout"])
    )
    eff_strict = bool(state.strict_gate or step.config.get("strict_gate", False))
    judge_model(
        target_art,
        against,
        evals=evals,
        data=eval_data,
        out=step_dir,
        strict_gate=eff_strict,
        judge_spec=step.config.get("judge"),
        criteria=step.config.get("criteria"),
    )
    rpath = step_dir / "receipt.json"
    rec = read_receipt(step_dir) if rpath.is_file() else {}
    state.artifacts[(step.id, "verdict")] = rpath
    state.objects[(step.id, "verdict")] = rec
    state.complete_step(
        step,
        step_dir,
        artifact_kind="verdict",
        artifact_path=rpath,
        metrics={"against": against, "eval": evals},
        detail=str(rpath),
    )
