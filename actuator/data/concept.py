"""A dataset from a concept: varied slots built held-out-first, written and checked column by column."""

from __future__ import annotations

import ast
import itertools
import json
import math
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.data.rows.types import DataRefusal
from actuator.data.synth import (
    BatchSynthPipeline,
    LeftOut,
    answered,
    keep,
    normal_prompt,
    now,
    preferred,
    prompt_text,
    ready,
    refuse_existing,
    some,
    turns,
    unread,
    usable,
    verdict,
    write_bundle,
)
from actuator.eval import providers
from actuator.io.atomic import atomic_write_json
from actuator.probes.reward import reward_functions, spec_problem
from actuator.recipes.data import ColumnSpec, ConceptDataSpec

CONCEPT_PLAN_SCHEMA = "actuator.concept-data-plan/v1"
CONCEPT_PREVIEW_SCHEMA = "actuator.concept-data-preview/v1"
CONCEPT_MANIFEST_SCHEMA = "actuator.concept-dataset-manifest/v1"
KNOWN_WRONG_ANSWER = "__ACTUATOR_KNOWN_WRONG_ANSWER_9f8e7d6c__"
_MOST_COMBINATIONS = 50_000
_CANDIDATE = re.compile(
    r"<candidate(?:\s+prob=['\"]?([0-9.]+)['\"]?)?[^>]*>(.*?)</candidate>", re.I | re.S
)
_SEVERAL = (
    "{asked}\n\nGenerate {count} genuinely distinct, high-quality candidates spanning different "
    "valid approaches. Assign each candidate a probability summing to 1.0 and wrap each one as:\n"
    '<candidate prob="0.25">...</candidate>'
)
_JUDGED = 'Reply with nothing but a JSON object: {"passed": true or false, "reason": "..."}'
_PROMPT = ColumnSpec(
    name="prompt",
    kind="prompt",
    template="Write one realistic, self-contained user request for the following concept.\n"
    "Concept: {concept}\n{variety_block}Return only the user prompt text, without preamble.",
)


def _answer(name: str, asked: str) -> ColumnSpec:
    return ColumnSpec(
        name=name,
        kind="completion",
        template=f"{asked}\nConcept: {{concept}}\n{{variety_block}}User request:\n{{prompt}}",
    )


SFT_COLUMNS = (
    _PROMPT,
    _answer(
        "completion",
        "Write an accurate, clear, well-structured assistant response to the user request.",
    ),
)
_COLUMNS = {
    "sft": SFT_COLUMNS,
    "kto": SFT_COLUMNS,
    "dpo": (
        _PROMPT,
        _answer(
            "chosen", "Write an accurate, clear, helpful assistant response to the user request."
        ),
        _answer(
            "rejected",
            "Write a plausible but flawed, overly vague, or suboptimal assistant response to the "
            "user request (for preference contrast).",
        ),
    ),
    "grpo": (
        ColumnSpec(
            name="prompt",
            kind="prompt",
            template="Write one self-contained, objectively verifiable problem or task for "
            "reinforcement learning.\nConcept: {concept}\n{variety_block}Return only the task "
            "prompt.",
        ),
        ColumnSpec(
            name="answer",
            kind="completion",
            template="Provide the exact, verified reference answer for the following task.\n"
            "Concept: {concept}\nTask:\n{prompt}\nReturn only the concise reference answer.",
        ),
    ),
}


def _varieties(spec: ConceptDataSpec, total: int) -> list[dict[str, str]]:
    axes = spec.axes
    rng = random.Random(spec.seed)
    combinations = math.prod(len(axis.values) for axis in axes)
    weighted = any(axis.weights for axis in axes)
    if axes and not weighted and total <= combinations <= _MOST_COMBINATIONS:
        every = list(itertools.product(*(axis.values for axis in axes)))
        rng.shuffle(every)
        names = [axis.name for axis in axes]
        return [dict(zip(names, values, strict=True)) for values in every[:total]]
    return [
        {
            axis.name: rng.choices(axis.values, weights=axis.weights)[0]
            if axis.weights
            else rng.choice(axis.values)
            for axis in axes
        }
        for _ in range(total)
    ]


def _named(spec: ConceptDataSpec) -> dict[str, Any]:
    return {k: getattr(spec, k) for k in ("name", "concept", "method", "provider", "mask_pii")}


def plan_concept_dataset(
    spec: ConceptDataSpec, *, out_path: str | Path | None = None
) -> dict[str, Any]:
    """What a build would ask for, slot by slot; no tokens are spent."""
    provider = providers.parse_provider_spec(spec.provider)
    providers.require_capability(spec.provider, "generation", context="concept dataset generation")
    columns = spec.columns or _COLUMNS[spec.method]
    calls = sum(column.kind != "code_check" for column in columns)
    total = spec.heldout_count + spec.count
    varieties = _varieties(spec, total)
    first = (spec.seed & 0x7FFFFFFF) * 10_000 + 1
    seeds = {"heldout": first, "train": first + spec.heldout_count + 1_000_000}
    share = {"heldout": varieties[: spec.heldout_count], "train": varieties[spec.heldout_count :]}
    slots = {
        split: [
            {
                "slot_id": f"{split}-{i:04d}",
                "split": split,
                "index": i,
                "seed": seeds[split] + i,
                "variety": variety,
            }
            for i, variety in enumerate(share[split])
        ]
        for split in ("heldout", "train")
    }
    plan = {
        "schema": CONCEPT_PLAN_SCHEMA,
        **_named(spec),
        "provider_info": provider.as_dict(),
        "provider_egress_notice": providers.provider_egress_notice(provider),
        "seed": spec.seed,
        "system_prompt": spec.system_prompt,
        "verifier": spec.verifier,
        "heldout_first": True,
        "counts": {"heldout": spec.heldout_count, "train": spec.count, "total": total},
        "calls_per_row": calls,
        "estimated_calls": total * calls,
        "estimated_preview_calls": min(5, total) * calls,
        "axes": [axis.model_dump(mode="json") for axis in spec.axes],
        "columns": [column.model_dump(mode="json") for column in columns],
        "heldout_slots": slots["heldout"],
        "train_slots": slots["train"],
    }
    if out_path is not None:
        plan["plan_file"] = str(atomic_write_json(out_path, plan, mode=0o644))
    return plan


class _Known(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _code_check(column: ColumnSpec, filled: str, known: Mapping[str, Any]) -> tuple[bool, str]:
    check = column.template.strip()
    kind = check.lower()
    answers = (known.get(name) for name in ("completion", "answer", "chosen"))
    answer = str(next(filter(None, answers), filled.strip()))
    if kind.startswith("regex:"):
        pattern = check[6:].strip()
        try:
            found = re.search(pattern, answer)
        except re.error as exc:
            raise DataRefusal(f"column {column.name!r}: invalid regex {pattern!r}: {exc}") from None
        return bool(found), "ok" if found else "regex_mismatch"
    if kind.startswith("json"):
        try:
            json.loads(answer)
        except ValueError:
            return False, "invalid_json"
        return True, "valid_json"
    if kind.startswith(("python", "ast")):
        fenced = re.search(r"```(?:python)?\s*([\s\S]*?)```", answer)
        try:
            ast.parse(fenced.group(1) if fenced else answer)
        except SyntaxError:
            return False, "invalid_python"
        return True, "valid_python"
    passed = bool(filled.strip())
    return passed, "ok" if passed else "empty_check"


def _verifier_check(verifier: str, row: Mapping[str, Any], known: Mapping[str, Any]) -> dict:
    given = {name: [value] for name, value in row.items()}
    wrong = known.get("known_wrong") or known.get("known_wrong_answer") or KNOWN_WRONG_ANSWER
    try:
        functions, weights = reward_functions(verifier, [row])
        weights = weights or [1.0] * len(functions)

        def score(answer: str) -> float:
            scores = [float(fn(completions=[answer], **given)[0]) for fn in functions]
            return sum(s * w for s, w in zip(scores, weights, strict=True)) / (sum(weights) or 1.0)

        reference, empty, bad = map(score, (row["answer"], "", str(wrong).strip()))
    except Exception as exc:
        return {"error": str(exc), "passed": False, "known_wrong_failed": False}
    return {
        "ref_score": reference,
        "empty_score": empty,
        "known_wrong_score": bad,
        "known_wrong_failed": not bad <= 0.0,
        "passed": reference >= 1.0 and empty <= 0.0 and bad <= 0.0,
    }


def _chance(written: str) -> float:
    try:
        return float(written) or 1.0
    except ValueError:
        return 1.0


class _Writer:
    """Writes the rows of one spec, and counts what its verifier made of them."""

    def __init__(self, spec: ConceptDataSpec) -> None:
        self.spec = spec
        self.plan = plan_concept_dataset(spec)
        self.columns: Sequence[ColumnSpec] = spec.columns or _COLUMNS[spec.method]
        self.pipe = BatchSynthPipeline(
            spec.provider, system_prompt=spec.system_prompt, mask_pii=spec.mask_pii, temperature=0.7
        )
        self.verified: Counter[str] = Counter()
        self.asked: dict[str, Mapping[str, Any]] = {}
        needed = {}
        for column in self.columns:
            if column.kind != "code_check":
                needs = "rubric_facts" if column.kind == "judge" else "generation"
                needed.setdefault((column.provider or spec.provider, needs), column.name)
        for (provider, needs), name in needed.items():
            ready(provider, needs, f"concept column {name!r}")

    def _judge(self, column: ColumnSpec, filled: str) -> dict[str, Any]:
        rubric = f"\n\nRubric:\n{column.rubric}" if column.rubric else ""
        said = self.pipe.judged(
            f"{filled}{rubric}\n\n{_JUDGED}", column.provider or self.spec.provider
        )
        passed, reason = verdict(said)
        return {"passed": passed, "reason": reason}

    def _text(self, column: ColumnSpec, filled: str, seed: int) -> tuple[str, int]:
        who = column.provider or self.spec.provider
        if not column.verbalized_sampling:
            return self.pipe.ask(filled, writer=who), 0
        reply = self.pipe.ask(_SEVERAL.format(asked=filled, count=column.verbalized_k), writer=who)
        found = [(p, said.strip()) for p, said in _CANDIDATE.findall(reply) if said.strip()]
        if not found:
            return reply, 1
        return random.Random(seed).choices(found, weights=[_chance(p) for p, _ in found])[0][
            1
        ], len(found)

    def row(self, slot: Mapping[str, Any]) -> dict[str, Any]:
        variety = slot["variety"]
        lines = "".join(f"- {name}: {value}\n" for name, value in variety.items())
        known = _Known(
            concept=self.spec.concept,
            method=self.spec.method,
            split=slot["split"],
            slot_id=slot["slot_id"],
            seed=slot["seed"],
            variety_block=f"Target attributes:\n{lines}" if variety else "",
            **variety,
        )
        checks: dict[str, Any] = {}
        candidates = {}
        for column in self.columns:
            name = column.name
            filled = column.template.format_map(known)
            if column.kind == "code_check":
                passed, detail = _code_check(column, filled, known)
                checks[name] = {"passed": passed, "detail": detail}
                problem = f"code_check_failed:{name}:{detail}"
            elif column.kind == "judge":
                checks[name] = self._judge(column, filled)
                reason = checks[name]["reason"]
                problem = f"{reason if unread([reason]) else 'judge_rejected'}:{name}"
            else:
                said, count = self._text(column, filled, slot["seed"])
                candidates |= some(**{name: count})
                known[name] = said.strip() and usable(said)
                problem = f"empty_column:{name}"
            if name in checks:
                known[name] = checks[name]["passed"]
            if column.required and not known[name]:
                raise LeftOut(problem)
        about = {
            "concept_name": self.spec.name,
            "method": self.spec.method,
            "split": slot["split"],
            "slot_id": slot["slot_id"],
            "seed": slot["seed"],
            "variety": variety,
            "provider": self.spec.provider,
            **some(
                checks=checks,
                verbalized_sampling_candidates=candidates,
                mask_pii=self.spec.mask_pii,
            ),
        }
        return self._shaped(known, about)

    def _shaped(self, known: Mapping[str, Any], about: dict[str, Any]) -> dict[str, Any]:
        def held(kind: str, *names: str) -> str:
            cols = (*names, *(c.name for c in self.columns if c.kind == kind))
            return next(
                (str(known[c]).strip() for c in cols if str(known.get(c) or "").strip()), ""
            )

        method = self.spec.method
        prompt = held("prompt", "prompt")
        if not prompt:
            raise LeftOut("missing_prompt")
        if method == "dpo":
            chosen = held("", "chosen")
            rejected = held("", "rejected")
            if not chosen or not rejected:
                raise LeftOut("missing_preference_pair")
            if chosen == rejected:
                raise LeftOut("identical_preference_pair")
            return preferred(prompt, chosen, rejected, about)
        if method != "grpo":
            completion = held("completion", "completion")
            if not completion:
                raise LeftOut("missing_completion")
            label = {"label": bool(known.get("label", True))} if method == "kto" else {}
            return {**answered(prompt, completion, about), **label}
        answer = held("completion", "answer", "solution", "reference")
        if not answer:
            raise LeftOut("missing_reference_answer")
        row = {"prompt": turns(prompt), "answer": answer, "solution": answer, "provenance": about}
        if self.spec.verifier is None:
            return row
        found = _verifier_check(self.spec.verifier, row, known)
        about["rl_sanity"] = found
        self.verified["kept" if found["passed"] else "dropped"] += 1
        if not found["passed"]:
            self.verified["known_wrong"] += found["known_wrong_failed"]
            raise LeftOut(
                "rl_sanity_known_wrong_failed"
                if found["known_wrong_failed"]
                else "rl_sanity_failed"
            )
        return row

    def new_row(self, slot: Mapping[str, Any]) -> dict[str, Any]:
        row = self.row(slot)
        asked = normal_prompt(prompt_text(row))
        earlier = self.asked.setdefault(asked, slot)
        if earlier is not slot:
            raise LeftOut(
                "duplicate_prompt" if earlier["split"] == slot["split"] else "heldout_overlap"
            )
        return row

    def counts(self) -> dict[str, Any]:
        return {
            "pii_redactions": self.pipe.redactions,
            "rl_sanity_kept": self.verified["kept"],
            "rl_sanity_dropped": self.verified["dropped"],
            "known_wrong_rejected": self.verified["known_wrong"],
        }


def preview_concept_dataset(spec: ConceptDataSpec, *, preview_count: int = 5) -> dict[str, Any]:
    if preview_count < 1:
        raise DataRefusal("preview_count must be at least 1.")
    writer = _Writer(spec)
    plan = writer.plan
    slots = [*plan["heldout_slots"], *plan["train_slots"]][:preview_count]
    rows, left = keep(slots, writer.row)
    return {
        "schema": CONCEPT_PREVIEW_SCHEMA,
        **_named(spec),
        "provider_egress_notice": plan["provider_egress_notice"],
        "requested_preview": preview_count,
        "generated": len(rows),
        "rejected": len(left),
        "judge_unread": unread(why for _, why in left),
        **writer.counts(),
        "rows": rows,
        "rejected_rows": [{"slot_id": slot["slot_id"], "reason": why} for slot, why in left],
        "plan_counts": plan["counts"],
        "estimated_full_calls": plan["estimated_calls"],
    }


def build_concept_dataset(spec: ConceptDataSpec, out_dir: str | Path) -> dict[str, Any]:
    out = Path(out_dir)
    refuse_existing(out, "train.jsonl", "heldout.jsonl")
    if spec.method == "grpo" and spec.verifier:
        problem = spec_problem(spec.verifier)
        if problem:
            raise DataRefusal(problem)
    writer = _Writer(spec)
    plan = writer.plan
    heldout, left = keep(plan["heldout_slots"], writer.new_row)
    train, left_train = keep(plan["train_slots"], writer.new_row)
    reasons = Counter(why for _, why in [*left, *left_train])
    manifest = {
        "schema": CONCEPT_MANIFEST_SCHEMA,
        **_named(spec),
        "status": "complete",
        "provider_egress_notice": plan["provider_egress_notice"],
        "seed": spec.seed,
        "verifier": spec.verifier,
        "heldout_built_first": True,
        "disjoint_seeds_verified": True,
        "heldout_rows": len(heldout),
        "train_rows": len(train),
        "requested": {"heldout": spec.heldout_count, "train": spec.count},
        "rejection_reasons": dict(reasons),
        "heldout_overlap_dropped": reasons["heldout_overlap"],
        "duplicate_dropped": reasons["duplicate_prompt"],
        **writer.counts(),
        "rejected_total": reasons.total(),
        "judge_unread": unread(reasons.elements()),
        "created": now(),
    }
    if not train or (spec.heldout_count and not heldout):
        atomic_write_json(out / "manifest.json", {**manifest, "status": "empty"}, mode=0o644)
        raise DataRefusal(
            f"0 usable {'held-out' if train else 'training'} rows (train={len(train)}, "
            f"heldout={len(heldout)}, rejection_reasons={dict(reasons)}); no rows were written."
        )
    files = {
        "heldout": ("heldout.jsonl", heldout),
        "train": ("train.jsonl", train),
        "plan": ("plan.json", plan),
    }
    return write_bundle(out, manifest, files)
