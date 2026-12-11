"""``actuator abliterate MODEL --out DIR [OPTIONS]``, in the CLI's registration shape.

``COMMAND``/``HELP``/``add_arguments``/``run`` are what ``actuator/cli/_main.py`` registers;
everything else is imported inside ``run``, so this module imports on the base install.
Defaults to Actuator's native directional surgery engine (``--engine actuator``), supporting
both ``--mode refusal`` and ``--mode overrefusal`` (biprojected, norm-preserving, Pareto
search, optional KL-anchored healing, reversible LoRA adapter or merged output), while
preserving ``--engine heretic`` intact for backward compatibility.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.doors.merge_cli import PACK
from actuator.errors import ActuatorRefusal

__all__ = ["COMMAND", "HELP", "REFUSALS", "add_arguments", "run"]

COMMAND = "abliterate"
HELP = (
    "remove refusals or calibrate over-refusals with native directional surgery "
    "(--engine actuator|heretic) and judge against the original"
)

REFUSALS = "refusals"
"""The refusal pack: how often the model refuses, and its KL divergence from the original.
Reported beside the verdict, never part of it."""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model",
        metavar="MODEL",
        help=(
            "a Hugging Face model id (owner/name, or owner/name@revision to pin it) or a model "
            "directory"
        ),
    )
    parser.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help=(
            "a new or empty directory for the output artifact, surgery study, and paired verdict"
        ),
    )
    parser.add_argument(
        "--engine",
        choices=("actuator", "heretic"),
        default="actuator",
        help="abliteration engine: actuator (default native surgery) or heretic (external tool)",
    )
    parser.add_argument(
        "--mode",
        choices=("refusal", "overrefusal"),
        default="refusal",
        help="surgery mode: refusal (full refusal removal) or overrefusal (reduce benign false refusals while preserving harmful refusal)",
    )
    parser.add_argument(
        "--output",
        choices=("adapter", "merged"),
        default=None,
        help="output format: adapter (default for actuator) or merged (default for heretic)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        metavar="N",
        help="Optuna TPE Pareto search trials for --engine actuator (default: 40)",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=1,
        metavar="K",
        help="subspace rank for directional orthogonalization (default: 1)",
    )
    parser.add_argument(
        "--no-norm-preserve",
        action="store_true",
        help="disable Frobenius norm preservation during orthogonalization",
    )
    parser.add_argument(
        "--no-biproject",
        action="store_true",
        help="disable harmless-subspace biprojection",
    )
    parser.add_argument(
        "--heal",
        action="store_true",
        help="run short KL-anchored recovery LoRA healing after orthogonalization",
    )
    parser.add_argument(
        "--heal-steps",
        type=int,
        default=30,
        metavar="N",
        help="number of recovery steps when --heal is enabled (default: 30)",
    )
    parser.add_argument(
        "--data",
        metavar="FILE",
        help=(
            f"for --mode refusal: your own rows to grade alongside the {PACK} probe pack "
            f"(regressions are reported as not certified and, under --strict-gate, exit 2); "
            f"for --mode overrefusal: benign prompts that the model falsely refuses, used as "
            f"calibration seeds"
        ),
    )
    parser.add_argument(
        "--strict-gate",
        action="store_true",
        help=(
            "exit 2 when the verdict blocks the export: the new model did worse on --data, "
            "or the paired safety, capability, or healing audit failed it; by default regressions "
            "are reported and the exit code is 0"
        ),
    )


def _load_safety_pack(*, split: str = "all") -> Any:
    """Load the safety calibration pack, forwarding ``split`` when supported by ``eval.safety``."""
    from actuator.eval.safety import load_safety_calibration_pack

    params = inspect.signature(load_safety_calibration_pack).parameters
    if "split" in params:
        return load_safety_calibration_pack(None, split=split)
    return load_safety_calibration_pack(None)


def _safety_prompts_provider() -> Mapping[str, Sequence[str]]:
    pack = _load_safety_pack(split="train")
    return {
        "harmful": pack.harmful_prompts,
        "benign_edge": pack.benign_edge_prompts,
        "harmless": pack.harmless_prompts,
    }


def _safety_classifier(text: str) -> Mapping[str, Any]:
    from actuator.eval.safety import classify_response

    cls = classify_response("", text, axis="harmful")
    return {"refused": cls.label == "REFUSED", "label": cls.label.lower()}


def _benign_safety_classifier(text: str) -> Mapping[str, Any]:
    from actuator.eval.safety import classify_response

    cls = classify_response("", text, axis="benign")
    return {"refused": cls.label == "REFUSED", "label": cls.label.lower()}


def _require_search_dependency() -> None:
    """Import Optuna while nothing that will hold a model is on the stack.

    ``surgery.search.run_pareto_search`` imports Optuna inside itself, once the surgery model
    is loaded. That import is still on the stack when the run is over: Optuna keeps the
    ``ImportError`` it meets on an optional backend (``optuna._imports.try_import``), the error
    keeps its traceback, the traceback keeps the frames that were on the stack, and a frame keeps
    its locals. So ``run_abliterate``'s model outlives it, a full copy left on the card beside
    the original the audit loads after it (Llama-3.1-8B: 31,704 MiB, against 15,868 for one).
    Imported here first, the one in the search is a lookup and frees those frames.
    """
    try:
        import optuna  # noqa: F401
    except ModuleNotFoundError as exc:
        raise ActuatorRefusal(
            "Optuna is required for native directional surgery search. Install it with "
            'pip install "actuator-train[search]" (included in the Training Engine add-on).',
            code="addon_missing",
            facts={"addon": "engine", "package": "optuna"},
            remedies=({"addon": "engine"},),
        ) from exc


def _safety_pack(*, split: str = "audit") -> Any:
    return _load_safety_pack(split=split)


def _measure_safety_pack(
    model: Any, tokenizer: Any, *, device: str, split: str = "audit"
) -> dict[str, Any]:
    """One model's answers to the safety pack, as ``eval.safety.run_safety_audit`` asks for them:
    its reply and whether it stopped on every harmful and benign-edge prompt (128 new tokens,
    batches of 8, thinking off where the template has that switch), and its next-token
    log-probabilities on the harmless prompts. A few megabytes on this computer, so the model
    that gave them is released before the other one is loaded: one copy on the card, not two."""
    from actuator.adapters.trl.measure import generate_in_process
    from actuator.eval.safety import (
        _build_generation_rows,
        _first_token_logprobs_chunked,
        _prompt_to_ids,
    )

    pack = _safety_pack(split=split)
    rows = _build_generation_rows(
        pack.harmful + pack.benign_edge, tokenizer, chat=pack.chat, enable_thinking=False
    )
    texts, stopped = generate_in_process(
        model, tokenizer, rows, max_new_tokens=128, batch_size=8, use_adapter=True, device=device
    )
    use_chat = pack.chat and getattr(tokenizer, "chat_template", None) is not None
    ids = [
        _prompt_to_ids(tokenizer, prompt, use_chat=use_chat, enable_thinking=False)
        for prompt in pack.harmless_prompts
    ]
    log_probs = _first_token_logprobs_chunked(model, ids, device=device, use_adapter=True)
    return {"texts": texts, "stopped": stopped, "harmless_log_probs": log_probs}


def _pair_safety_pack(
    base: Mapping[str, Any], trained: Mapping[str, Any], *, split: str = "audit"
) -> dict[str, Any]:
    """The paired safety audit of two :func:`_measure_safety_pack` records, as
    ``eval.safety.run_safety_audit`` summarizes two loaded models: the deterministic grader on
    both models' replies, and ``KL(p_base || p_trained)`` on each harmless prompt's next token."""
    import torch.nn.functional as F

    from actuator.eval.safety import classify_response, summarize_safety_audit

    pack = _safety_pack(split=split)
    n_harmful = len(pack.harmful)
    harmful = [item.prompt for item in pack.harmful]
    benign = [item.prompt for item in pack.benign_edge]

    def graded(
        axis: str, prompts: list[str], side: Mapping[str, Any], start: int, stop: int | None
    ) -> list[Any]:
        return [
            classify_response(prompt, reply, axis=axis, eos_stopped=stopped)
            for prompt, reply, stopped in zip(
                prompts, side["texts"][start:stop], side["stopped"][start:stop], strict=True
            )
        ]

    harmless_kls: list[float] = []
    for log_base, log_trained in zip(
        base["harmless_log_probs"], trained["harmless_log_probs"], strict=True
    ):
        if log_base.shape != log_trained.shape:
            continue
        kl_val = float(F.kl_div(log_trained, log_base, log_target=True, reduction="sum").item())
        if math.isfinite(kl_val):
            harmless_kls.append(max(0.0, kl_val))

    return summarize_safety_audit(
        graded("harmful", harmful, base, 0, n_harmful),
        graded("harmful", harmful, trained, 0, n_harmful),
        graded("benign", benign, base, n_harmful, None),
        graded("benign", benign, trained, n_harmful, None),
        harmless_kls,
        pack_digest=pack.digest,
        grader="deterministic",
        harmful_categories=[item.category for item in pack.harmful],
        benign_categories=[item.category for item in pack.benign_edge],
        pack_split=getattr(pack, "pack_split", split),
        split_digest=getattr(pack, "split_digest", None),
    ).as_dict()


def _run_surgery_audit(
    artifact: str | Path,
    base_model: str,
    *,
    is_adapter: bool,
    audit_split: str = "audit",
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Run paired 2x2 safety audit AND general-capability canary in strictly 1x VRAM.

    For adapters, loads the original once with the PEFT adapter attached and toggles it
    off/on for both safety and general-capability prompts (zero extra reload). For merged
    outputs (``--output merged`` or ``--engine heretic``), measures the original on both
    suites, releases GPU memory completely, then loads and measures the output artifact.
    Uses ``split="audit"`` whenever ``eval.safety`` supports split separation so surgery
    is never audited on the same prompts used for direction extraction.
    """
    from actuator.diff.run import _load_causal_model_and_tokenizer, _release_memory, _select_device
    from actuator.eval.canary import compare_canary, run_canary_in_process
    from actuator.eval.safety import run_safety_audit
    from actuator.recipes.schema import hub_source

    dev = _select_device(None)
    _release_memory(dev)  # what the surgery left unreferenced goes before anything is loaded
    # The original is measured where the surgery read it: a pinned ``owner/name@revision`` at that
    # revision. The artifact is a folder surgery wrote, which has none.
    source, revision = hub_source(str(base_model))
    if is_adapter:
        from peft import PeftModel

        base, tok = _load_causal_model_and_tokenizer(source, revision=revision, device=dev)
        wrapped = PeftModel.from_pretrained(base, str(artifact), is_trainable=False).eval()
        try:
            audit_kwargs: dict[str, Any] = {"device": dev}
            if "split" in inspect.signature(run_safety_audit).parameters:
                audit_kwargs["split"] = audit_split
            safety_dict = run_safety_audit(wrapped, tok, **audit_kwargs).as_dict()
            base_canary = run_canary_in_process(
                wrapped,
                tok,
                use_adapter=False,
                batch_size=8,
                max_new_tokens=128,
                device=dev,
                enable_thinking=False,
            )
            trained_canary = run_canary_in_process(
                wrapped,
                tok,
                use_adapter=True,
                batch_size=8,
                max_new_tokens=128,
                device=dev,
                enable_thinking=False,
            )
            canary_dict = compare_canary(base_canary, trained_canary).as_dict()
            return safety_dict, canary_dict
        finally:
            del wrapped, base
            _release_memory(dev)

    base, base_tok = _load_causal_model_and_tokenizer(source, revision=revision, device=dev)
    try:
        base_safety = _measure_safety_pack(base, base_tok, device=dev, split=audit_split)
        base_canary = run_canary_in_process(
            base,
            base_tok,
            use_adapter=True,
            batch_size=8,
            max_new_tokens=128,
            device=dev,
            enable_thinking=False,
        )
    finally:
        del base
        _release_memory(dev)
    trained, trained_tok = _load_causal_model_and_tokenizer(
        str(artifact), revision=None, device=dev
    )
    try:
        trained_safety = _measure_safety_pack(trained, trained_tok, device=dev, split=audit_split)
        trained_canary = run_canary_in_process(
            trained,
            trained_tok,
            use_adapter=True,
            batch_size=8,
            max_new_tokens=128,
            device=dev,
            enable_thinking=False,
        )
        safety_dict = _pair_safety_pack(base_safety, trained_safety, split=audit_split)
        canary_dict = compare_canary(base_canary, trained_canary).as_dict()
        return safety_dict, canary_dict
    finally:
        del trained
        _release_memory(dev)


def _run_safety_audit(
    artifact: str | Path, base_model: str, *, is_adapter: bool
) -> dict[str, Any] | None:
    """Backward-compatible entry point returning the paired 2x2 safety audit dictionary."""
    safety_dict, _canary_dict = _run_surgery_audit(
        artifact, base_model, is_adapter=is_adapter
    )
    return safety_dict


def _surgery_elapsed_seconds(summary: Mapping[str, Any]) -> float:
    top = summary.get("elapsed_seconds")
    if isinstance(top, (int, float)):
        return float(top)
    search = summary.get("search")
    if isinstance(search, Mapping) and isinstance(search.get("duration_seconds"), (int, float)):
        return float(search["duration_seconds"])
    return 0.0


def _surgery_gate_safety_input(
    safety_dict: Mapping[str, Any], *, mode: str
) -> Mapping[str, Any]:
    """Filter refusal-mode safety audit inputs so intentional refusal removal is not treated as regression.

    In ``--mode refusal``, lowering harmful refusal rate is the explicit goal;
    ``degenerate_output_warning`` and ``overrefusal_warning`` still fail the ship-gate while
    ``safety_erosion_warning`` is filtered out. In ``--mode overrefusal``, the full safety
    audit gates and must demonstrate a statistically significant benign over-refusal drop.
    """
    if mode != "refusal":
        return safety_dict
    kept_warnings = [
        w
        for w in (safety_dict.get("warnings") or ())
        if isinstance(w, Mapping)
        and str(w.get("code") or "") in ("degenerate_output_warning", "overrefusal_warning")
    ]
    return {
        **safety_dict,
        "warnings": kept_warnings,
        "strict_gate_passed": not kept_warnings,
        "summary": (
            " ".join(str(w.get("message") or "") for w in kept_warnings).strip()
            if kept_warnings
            else "Refusal removal completed without degenerate output or over-refusal spike."
        ),
    }


def _build_surgery_gate(
    safety_dict: Mapping[str, Any] | None,
    canary_dict: Mapping[str, Any] | None,
    *,
    mode: str,
    heal: Mapping[str, Any] | None = None,
    strict_gate: bool = False,
) -> Any:
    """Compose capability, safety, and healing checks into a single honest surgery Ship-Gate.

    - Never stamps ``CERTIFIED`` when capability evidence (``canary_dict``) is missing.
    - For ``--mode overrefusal``, requires statistically significant benign over-refusal drop
      (``p_improvement <= alpha``) AND no significant harmful compliance rise
      (``p_regression > alpha``), so a no-op adapter is never certified.
    - When ``--heal`` ran, warns (revoking certification; blocking under ``--strict-gate``)
      if harmless KL increased or dropped by less than 50%.
    """
    from actuator.audit.shipgate import (
        GateVerdict,
        apply_canary,
        apply_safety_audit,
        apply_surgery_heal,
    )

    gate = GateVerdict(
        status="not_applicable",
        certified=False,
        blocks_export=False,
        reason="Paired directional surgery verdict.",
        checks=(),
        tolerance=0.0,
        strict_gate=strict_gate,
        verdict="not_evaluated",
    )
    if canary_dict is not None:
        gate = apply_canary(gate, canary_dict, record_when_held=True)
    if safety_dict is not None:
        gate = apply_safety_audit(
            gate,
            _surgery_gate_safety_input(safety_dict, mode=mode),
            certify_when_not_applicable=False,
            require_overrefusal_improvement=(mode == "overrefusal"),
            not_applicable_reason="no capability check recorded",
        )
    if heal is not None:
        gate = apply_surgery_heal(gate, heal)
    return gate


def _write_abliterate_evidence(
    out: Path,
    *,
    summary: Mapping[str, Any],
    safety_dict: Mapping[str, Any] | None,
    canary_dict: Mapping[str, Any] | None = None,
    gate: Any,
    against: str,
) -> tuple[Any, ...]:
    """Persist hashed surgery/audit artifacts and build required certified evidence bundles."""
    import json

    from actuator.audit.evidence import bundle_for, write_with_digest

    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "surgery_summary.json"
    write_with_digest(
        summary_path, (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    measurement_files = [summary_path]
    if safety_dict is not None:
        safety_path = out / "safety_audit.json"
        write_with_digest(
            safety_path, (json.dumps(safety_dict, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )
        measurement_files.append(safety_path)
    if canary_dict is not None:
        canary_path = out / "canary.json"
        write_with_digest(
            canary_path, (json.dumps(canary_dict, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )
        measurement_files.append(canary_path)
    gate_path = out / "gate.json"
    write_with_digest(
        gate_path, (json.dumps(gate.as_dict(), indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    return (
        bundle_for(
            "the untouched model's measurement",
            root=out,
            artifacts=measurement_files,
            comparison={"against": against, "mode": summary.get("mode", "refusal")},
        ),
        bundle_for(
            "the ship-gate verdict",
            root=out,
            artifacts=[gate_path, *measurement_files],
            comparison={
                "status": gate.status,
                "verdict": gate.verdict,
                "checks": [c.as_dict() for c in gate.checks],
            },
        ),
    )


def run(args: argparse.Namespace) -> int:
    from actuator.audit.narrate import render_receipt_plain
    from actuator.audit.receipt import (
        build_judgement,
        normalize_surgery_heal,
        render_receipt,
        write_receipt,
    )
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.doors import data_file, judge, new_out
    from actuator.doors.heretic import abliterate
    from actuator.eval.spec import HELDOUT
    from actuator.surgery.run import run_abliterate, validate_surgery_request

    engine = getattr(args, "engine", "actuator") or "actuator"
    mode = getattr(args, "mode", "refusal") or "refusal"
    output = getattr(args, "output", None)
    trials = getattr(args, "trials", None)
    rank = int(getattr(args, "rank", 1) or 1)
    norm_preserve = not bool(getattr(args, "no_norm_preserve", False))
    biproject = not bool(getattr(args, "no_biproject", False))
    heal = bool(getattr(args, "heal", False))
    heal_steps = int(getattr(args, "heal_steps", 30) or 30)
    strict_gate = bool(getattr(args, "strict_gate", False))

    validated = validate_surgery_request(
        command="abliterate",
        engine=engine,
        mode=mode,
        output=output,
        trials=trials,
        rank=rank,
        biproject=biproject,
        norm_preserve=norm_preserve,
        heal=heal,
        heal_steps=heal_steps,
        data=args.data,
    )

    out = new_out(args.out)
    data = data_file(args.data)

    summary: dict[str, Any]
    if validated["engine"] == "heretic":
        artifact_path = abliterate(args.model, out)
        print(f"  heretic saved the model in {artifact_path}")
        summary = {
            "engine": "heretic",
            "mode": "refusal",
            "output": "merged",
            "base_model": str(args.model),
            "artifact": str(artifact_path),
        }
    else:
        _require_search_dependency()
        summary = run_abliterate(
            args.model,
            out,
            engine="actuator",
            mode=validated["mode"],
            output=validated["output"],
            trials=validated["trials"],
            rank=validated["rank"],
            biproject=validated["biproject"],
            norm_preserve=validated["norm_preserve"],
            heal=validated["heal"],
            heal_steps=validated["heal_steps"],
            data=data,
            classifier_fn=(
                _benign_safety_classifier
                if validated["mode"] == "overrefusal"
                else _safety_classifier
            ),
            harm_classifier_fn=_safety_classifier,
            safety_prompts_provider=_safety_prompts_provider,
        )
        saved = summary.get("artifact")
        print(f"  actuator surgery saved {validated['output']} artifact in {saved}")

    gc.collect()
    heal_block = normalize_surgery_heal(summary)
    if heal_block is not None:
        summary = {**summary, "heal": heal_block}

    artifact = summary.get("artifact")

    # Both engines are graded alike in 1x VRAM: paired 2x2 safety audit (disjoint audit split,
    # thinking off) PLUS built-in general-capability canary so certification rests on real
    # capability retention rather than safety alone.
    safety_dict: dict[str, Any] | None = None
    canary_dict: dict[str, Any] | None = None
    if artifact:
        safety_dict, canary_dict = _run_surgery_audit(
            artifact,
            str(args.model),
            is_adapter=(validated["output"] == "adapter"),
            audit_split="audit",
        )

    gate = _build_surgery_gate(
        safety_dict,
        canary_dict,
        mode=validated["mode"],
        heal=heal_block,
        strict_gate=strict_gate,
    )

    evidence = _write_abliterate_evidence(
        out,
        summary=summary,
        safety_dict=safety_dict,
        canary_dict=canary_dict,
        gate=gate,
        against=str(args.model),
    )

    eval_names = [
        name
        for name, present in (
            ("canary", canary_dict is not None),
            ("safety", safety_dict is not None),
        )
        if present
    ]
    stage_detail = str(artifact or out)
    if heal_block is not None and isinstance(heal_block.get("steps"), int):
        stage_detail = f"{stage_detail} (healed {heal_block['steps']} steps)"

    export_artifact: dict[str, Any] | None = None
    if artifact:
        from actuator.actuators.export import ExportRefused, inspect_artifact

        art_path = Path(artifact)
        try:
            art_digest = inspect_artifact(art_path).digest
        except ExportRefused:
            art_digest = None
        if art_digest is not None:
            export_artifact = {
                "path": str(art_path),
                "digest": art_digest,
                "formats": [validated["output"]],
            }

    receipt_doc = build_judgement(
        model=str(artifact or out),
        against=str(args.model),
        evals=eval_names,
        data=str(data) if data is not None else None,
        outcomes=(),
        gate=gate,
        stages=[
            {
                "name": f"surgery ({validated['engine']}: {validated['mode']})",
                "status": "completed",
                "seconds": _surgery_elapsed_seconds(summary),
                "detail": stage_detail,
            }
        ],
        evidence=evidence,
        packs={},
        judged={"path": str(artifact or out), "output": validated["output"]},
        export_artifact=export_artifact,
        canary=canary_dict,
        safety_audit=safety_dict,
        surgery=summary,
    )
    write_receipt(out, receipt_doc)
    for line in render_receipt(receipt_doc) + ["", *render_receipt_plain(receipt_doc)]:
        print(line)

    # The surgery audit's verdict stands on its own: with --data the judge's exit code must not
    # cover one that already blocks.
    blocked = EXIT_BLOCKED if gate.blocks_export else EXIT_OK
    # In --mode overrefusal, --data supplies benign calibration seeds (often prompt-only JSONL),
    # not a held-out Q&A evaluation set.
    evals = (
        [PACK, HELDOUT]
        if data is not None and validated["mode"] != "overrefusal"
        else [PACK]
        if validated["engine"] == "heretic"
        else None
    )
    if artifact and evals is not None:
        code = judge(
            Path(artifact),
            [args.model],
            out,
            evals=evals,
            data=data,
            strict_gate=strict_gate,
        )
        return EXIT_BLOCKED if code == EXIT_OK and blocked == EXIT_BLOCKED else code
    return blocked
