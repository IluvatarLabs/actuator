"""Compare two arms of harness rollouts task by task, and pack what the judged arm needs."""

from __future__ import annotations

import math
import shutil
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from statistics import median
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.sanity import check_trajectory_sanity
from actuator.eval.spec import _unbiased_pass_at_k
from actuator.eval.stats import (
    ALPHA,
    continuous_paired_test,
    continuous_significant_improvement,
    continuous_significant_regression,
    paired_verdict_statistics,
    significant_regression,
)
from actuator.harness.contracts import (
    HarnessPatchArtifact,
    HarnessVerdictReport,
    RolloutResult,
    normalize_reasoning,
    reasoning_advice,
    reasoning_known,
    reasoning_warning,
)
from actuator.harness.refine import is_scored_rollout
from actuator.io.atomic import atomic_write_json, read_json
from actuator.io.frontmatter import split_front_matter
from actuator.io.safe_tree import files_digest, open_sealed, seal_tree

_TOKEN_BUDGETS = (1024, 2048, 4096, 8192, 16384, 32768)
_MIN_JOINT = 10
_MEASURES = {
    "output_tokens": "output_tokens",
    "reasoning_tokens": "reasoning_tokens",
    "tool_calls": "n_tool_calls",
    "wall_s": "wall_s",
}
_PAIRED = ("output_tokens", "tool_calls", "wall_s")
Arm = dict[str, list[RolloutResult]]
_write_json = partial(atomic_write_json, sort_keys=True, ensure_ascii=True, mode=0o644)


def _passed(rollout: RolloutResult) -> bool:
    return rollout.correctness >= 1.0


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _by_task(rollouts: Sequence[RolloutResult], label: str, k_attempts: int) -> Arm:
    if not rollouts:
        raise ValueError(f"{label}_rollouts must be non-empty")
    arm: Arm = defaultdict(list)
    for r in rollouts:
        task = str(r.task_id).strip()
        if not task:
            raise ValueError(f"{label}_rollouts contains a rollout with an empty task_id")
        for name in ("correctness", "wall_s"):
            val = getattr(r, name)
            if not math.isfinite(val):
                raise ValueError(
                    f"{label}_rollouts task {task!r} attempt {r.attempt_idx} has non-finite {name}={val!r}"
                )
        arm[task].append(r)
    for task, attempts in arm.items():
        if len(attempts) != k_attempts:
            raise ValueError(
                f"{label}_rollouts task {task!r} has {len(attempts)} attempt(s), expected k_attempts={k_attempts}"
            )
        if len({r.attempt_idx for r in attempts}) != k_attempts:
            raise ValueError(
                f"{label}_rollouts task {task!r} contains duplicate attempt_idx values"
            )
        attempts.sort(key=lambda r: r.attempt_idx)
    return dict(arm)


def _summary(values: Sequence[float]) -> dict[str, float]:
    return (
        {"mean": round(_mean(values), 4), "median": round(float(median(values)), 4)}
        if values
        else {"mean": 0.0, "median": 0.0}
    )


def _changes(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, float | None]:
    moved: dict[str, float | None] = {}
    for name in _MEASURES:
        if name in before:
            old = before[name]["mean"]
            delta = after[name]["mean"] - old
            moved[f"{name}_delta"] = round(delta, 4)
            moved[f"{name}_delta_pct"] = round(delta / old * 100.0, 2) if old else None
    return moved


def arm_efficiency(rollouts: Sequence[RolloutResult]) -> dict[str, Any]:
    """What an arm's scored attempts used in tokens, tool calls and time."""
    scored = [r for r in rollouts if is_scored_rollout(r)]
    return {
        "n_attempts": len(scored),
        "n_unscored": len(rollouts) - len(scored),
        **{n: _summary([getattr(r, f) for r in scored]) for n, f in _MEASURES.items()},
    }


def _solved_within(budget: int, base: Arm, candidate: Arm, k_attempts: int) -> dict[str, Any]:
    row: dict[str, Any] = {"max_output_tokens": budget}
    avgs = []
    for side, arm in (("base", base), ("candidate", candidate)):
        hits = [
            sum(_passed(r) and r.output_tokens <= budget for r in tries) for tries in arm.values()
        ]
        avgs.append(_mean([n / k_attempts for n in hits]))
        row[f"{side}_avg_solved_rate"] = round(avgs[-1], 4)
        row[f"{side}_any_solved_rate"] = round(sum(map(bool, hits)) / len(hits), 4)
    row["delta_avg_solved_rate"] = round(avgs[1] - avgs[0], 4)
    return row


def _jointly_solved(base: Arm, candidate: Arm, *, n_compared: int, alpha: float) -> dict[str, Any]:
    joint = [t for t in base if all(map(_passed, [*base[t], *candidate[t]]))]
    few = len(joint) < _MIN_JOINT
    block: dict[str, Any] = {
        "definition": "all_k_attempts_pass_in_both_arms",
        "n_joint": len(joint),
        "n_joint_share": round(len(joint) / n_compared, 4),
        "min_n_joint_for_claim": _MIN_JOINT,
        "efficiency_claim_suppressed": few,
        "suppression_reason": (
            f"n_joint={len(joint)} < {_MIN_JOINT}; jointly-solved subset is too small to "
            "separate efficiency gains from survivorship bias."
        )
        if few
        else None,
        "delta_claim": None,
    }
    if not joint:
        return block
    used = [
        {
            name: [_mean([getattr(r, _MEASURES[name]) for r in arm[t]]) for t in joint]
            for name in _PAIRED
        }
        for arm in (base, candidate)
    ]
    before, after = ({n: _summary(v) for n, v in side.items()} for side in used)
    block |= {"base": before, "candidate": after}
    if not few:
        test = continuous_paired_test(
            used[0]["output_tokens"], used[1]["output_tokens"], higher_is_better=False, alpha=alpha
        )
        block["delta_claim"] = {
            **_changes(before, after),
            "tokens_significantly_lower": continuous_significant_improvement(test, alpha=alpha),
            "tokens_p_two_sided": round(test["wilcoxon"]["p_two_sided"], 6),
        }
    return block


def _pass_rates(base: Arm, candidate: Arm, k_attempts: int, alpha: float) -> dict[str, Any]:
    if not base:
        return {
            **dict.fromkeys(
                (
                    "pass_at_1",
                    "pass_at_k",
                    "pass_pow_k",
                    "mcnemar_pass_at_1",
                    "mcnemar_any_success_pass_at_k",
                )
            ),
            "pass_at_m": {},
        }
    hits = [[sum(map(_passed, tries)) for tries in arm.values()] for arm in (base, candidate)]

    def rates(share: Callable[[int], float]) -> dict[str, float]:
        b, a = (_mean([share(p) for p in side]) for side in hits)
        return {"base": round(b, 4), "candidate": round(a, 4), "delta": round(a - b, 4)}

    each = {
        m: rates(partial(_unbiased_pass_at_k, k_attempts, k=m)) for m in range(1, k_attempts + 1)
    }
    solved = [[float(n > 0) for n in side] for side in hits]
    test = paired_verdict_statistics(*solved, alpha=alpha)
    return {
        "pass_at_1": each[1],
        "pass_at_k": {
            "k": k_attempts,
            **each[k_attempts],
            "base_solved_tasks": int(sum(solved[0])),
            "candidate_solved_tasks": int(sum(solved[1])),
            "denominator_tasks": len(base),
        },
        "pass_pow_k": {"k": k_attempts, **rates(lambda p: float(p == k_attempts))},
        "pass_at_m": {
            f"pass@{m}": {s: r[s] for s in ("base", "candidate")} for m, r in each.items()
        },
        "mcnemar_pass_at_1": test if k_attempts == 1 else None,
        "mcnemar_any_success_pass_at_k": test,
    }


def _effort_frontier(arms: Mapping[str, Sequence[RolloutResult]]) -> dict[str, Any]:
    if not arms:
        return {
            "status": "skipped",
            "reason": "No effort-frontier arms provided.",
            "arms": {},
            "pareto_frontier": [],
        }
    scored: dict[str, Arm] = {}
    counts: dict[str, dict[str, Any]] = {}
    for name, rollouts in arms.items():
        arm: Arm = defaultdict(list)
        for r in rollouts:
            if is_scored_rollout(r):
                arm[str(r.task_id)].append(r)
        scored[name] = arm
        n_scored = sum(map(len, arm.values()))
        left_out = len(rollouts) - n_scored
        counts[name] = {
            "n_rollouts": len(rollouts),
            "n_scored": n_scored,
            "n_unscored": left_out,
            "infra_errors": left_out,
        }
    tasks = sorted({str(r.task_id) for rs in arms.values() for r in rs})
    compared = [t for t in tasks if all(t in arm for arm in scored.values())]
    excluded = [t for t in tasks if t not in compared]
    if not compared:
        msg = (
            "No task had a scored attempt in every effort arm (each attempt that "
            "failed on this computer is left out), so the arms cannot be compared."
        )
        return {
            "status": "unscored",
            "reason": msg,
            "arms": counts,
            "pareto_frontier": [],
            "excluded_task_ids": excluded,
        }
    for name, arm in scored.items():
        asked = [str(r.task_id) for r in arms[name]]
        complete = [arm[t] for t in compared if len(arm[t]) == asked.count(t)]
        solved = [float(any(map(_passed, tries))) for tries in complete]
        attempts = [r for t in compared for r in arm[t]]
        used = arm_efficiency(attempts)
        counts[name] |= {
            "n_tasks": len(compared),
            "n_scored": len(attempts),
            "avg_at_k": round(_mean([_mean([r.correctness for r in arm[t]]) for t in compared]), 4),
            "pass_at_k": round(_mean(solved), 4) if solved else None,
            "n_tasks_all_attempts_scored": len(complete),
            "median_output_tokens": used["output_tokens"]["median"],
            **{f"mean_{m}": used[m]["mean"] for m in _MEASURES},
        }
    place = {n: (-c["avg_at_k"], c["mean_output_tokens"]) for n, c in counts.items()}
    frontier = [
        n
        for n, own in sorted(place.items())
        if not any(o != own and o[0] <= own[0] and o[1] <= own[1] for o in place.values())
    ]
    names = " ".join(arms).lower()
    both = any(w in names for w in ("base", "ref")) and any(
        w in names for w in ("cand", "adapter", "trained", "coopt")
    )
    return {
        "status": "evaluated",
        "arms": counts,
        "pareto_frontier": frontier,
        "coverage_note": (
            "Both base and candidate arms represented."
            if both
            else "Include both base and candidate effort arms for an apples-to-apples frontier."
        ),
        "n_tasks_compared": len(compared),
        "excluded_task_ids": excluded,
    }


def evaluate_harness_verdict(
    base_rollouts: Sequence[RolloutResult],
    candidate_rollouts: Sequence[RolloutResult],
    *,
    k_attempts: int,
    expected_n: int | None = None,
    split_digests: Mapping[str, str] | None = None,
    test_reads: int = 1,
    effort_frontier_arms: Mapping[str, Sequence[RolloutResult]] | None = None,
    alpha: float = ALPHA,
    trained_reasoning: Mapping[str, Any] | None = None,
    evaluated_reasoning: Mapping[str, Any] | None = None,
) -> HarnessVerdictReport:
    """Whether the candidate solves the held-back tasks better than the base."""
    if k_attempts < 1:
        raise ValueError(f"k_attempts must be >= 1, got {k_attempts}")
    if expected_n is not None and expected_n < 1:
        raise ValueError(f"expected_n must be >= 1 when provided, got {expected_n}")
    if test_reads < 0:
        raise ValueError(f"test_reads cannot be negative, got {test_reads}")
    rollouts = {"base": base_rollouts, "candidate": candidate_rollouts}
    base, candidate = (_by_task(given, side, k_attempts) for side, given in rollouts.items())
    if base.keys() != candidate.keys():
        only_b, only_c = (
            sorted(a.keys() - b.keys())[:5] for a, b in ((base, candidate), (candidate, base))
        )
        raise ValueError(
            f"Paired harness evaluation requires identical task_id sets in both arms "
            f"(only in base: {only_b}, only in candidate: {only_c})."
        )
    if expected_n not in (None, len(base)):
        raise ValueError(
            f"Raw-JSON audit mismatch: expected_n={expected_n} unique tasks, found unique_task_ids={len(base)}."
        )
    tasks = sorted(base)
    broken = {side: sum(not is_scored_rollout(r) for r in rs) for side, rs in rollouts.items()}
    scored = [
        {t: list(filter(is_scored_rollout, arm[t])) for t in tasks} for arm in (base, candidate)
    ]
    compared = [t for t in tasks if all(arm[t] for arm in scored)]
    infra_errors = sum(broken.values())
    if not compared:
        raise ActuatorRefusal(
            f"None of the {len(tasks)} held-back tasks could be scored in both arms: every "
            f"attempt at {'it' if len(tasks) == 1 else 'them'} failed on this computer (Docker, a "
            "task container or the model server) before a score, so there is nothing to judge. "
            "Fix the cause and judge again.",
            code="refused",
            facts={"tasks": len(tasks), "infra_errors": infra_errors},
        )
    means = [[_mean([r.correctness for r in arm[t]]) for t in compared] for arm in scored]
    test = continuous_paired_test(*means, higher_is_better=True, alpha=alpha)
    low, high = (float(b or 0.0) for b in test.get("bootstrap_ci") or (0.0, 0.0))
    before, after = map(_mean, means)
    verdict = "indeterminate"
    if not infra_errors:
        if continuous_significant_regression(test, alpha=alpha):
            verdict = "regressed"
        elif continuous_significant_improvement(test, alpha=alpha) and low > 0.0:
            verdict = "improved"
        elif (
            after == before
            and not test.get("better")
            and not test.get("worse")
            and significant_regression(better=0, worse=len(compared), alpha=alpha)
        ):
            verdict = "tied"
    whole = [t for t in compared if all(len(arm[t]) == k_attempts for arm in scored)]
    complete = [{t: arm[t] for t in whole} for arm in (base, candidate)]
    wilcoxon = test.get("wilcoxon") or {}
    audit: dict[str, Any] = {
        "expected_n": expected_n,
        "unique_task_ids": len(tasks),
        "k_attempts": k_attempts,
        "total_attempts_per_arm": len(tasks) * k_attempts,
        "n_tasks_compared": len(compared),
        "unscored_task_ids": [t for t in tasks if t not in compared],
        "n_tasks_all_attempts_scored": len(whole),
    }
    for side, arm in zip(rollouts, complete):
        audit |= {
            f"{side}_rollouts": len(rollouts[side]),
            f"{side}_infra_errors": broken[side],
            f"{side}_timed_out": sum(bool(r.timed_out) for r in rollouts[side]),
            f"{side}_pass_attempts": sum(_passed(r) for tries in arm.values() for r in tries),
        }
    described = {
        "label": "descriptive_only",
        **_pass_rates(*complete, k_attempts, alpha),
        "avg_at_k_stats": {
            **{name: int(test.get(name, 0)) for name in ("better", "worse", "ties")},
            "wilcoxon": wilcoxon,
            "bootstrap_ci": [round(low, 4), round(high, 4)],
            "alpha": alpha,
        },
        "audit": audit,
    }
    used = {side: arm_efficiency(given) for side, given in rollouts.items()}
    joint = _jointly_solved(*complete, n_compared=len(compared), alpha=alpha)
    efficiency = {
        "unconditional": {**used, "deltas": _changes(used["base"], used["candidate"])},
        "token_budget_curve": [
            _solved_within(b, *complete, k_attempts) for b in (_TOKEN_BUDGETS if whole else ())
        ],
        "jointly_solved": joint,
        **{n: joint[n] for n in ("n_joint", "n_joint_share", "efficiency_claim_suppressed")},
    }
    sanity = {side: check_trajectory_sanity(given) for side, given in rollouts.items()}
    return HarnessVerdictReport(
        primary_metric="avg@k",
        k_attempts=k_attempts,
        n_test=len(tasks),
        unique_task_ids=len(tasks),
        infra_errors=infra_errors,
        base_avg_at_k=before,
        candidate_avg_at_k=after,
        delta_avg_at_k=after - before,
        ci_95_low=low,
        ci_95_high=high,
        p_value=wilcoxon.get("p_two_sided"),
        verdict=verdict,
        descriptive_metrics=described,
        efficiency=efficiency,
        effort_frontier=None
        if effort_frontier_arms is None
        else _effort_frontier(effort_frontier_arms),
        sanity={"passed": bool(sanity["candidate"]["passed"]), **sanity},
        split_digests=dict(split_digests or {}),
        test_reads=test_reads,
        trained_reasoning=normalize_reasoning(trained_reasoning),
        evaluated_reasoning=normalize_reasoning(evaluated_reasoning),
        reasoning_warning=reasoning_warning(trained_reasoning, evaluated_reasoning),
    )


def _card(readme: Path) -> tuple[dict[str, Any] | None, str]:
    import yaml

    text = readme.read_text(encoding="utf-8") if readme.is_file() else ""
    try:
        header, body = split_front_matter(text)
    except yaml.YAMLError:
        return None, text
    return header if header is None or isinstance(header, dict) else {}, body


def _tag_adapter(adapter: Path, reasoning: Mapping[str, Any]) -> None:
    import yaml

    readme = adapter / "README.md"
    header, body = _card(readme)
    if header is None:
        header = {"library_name": "peft", "tags": ["actuator", "lora"]}
        base = str(
            (read_json(adapter / "adapter_config.json") or {}).get("base_model_name_or_path") or ""
        ).strip()
        if base and not Path(base).expanduser().is_dir():
            header = {"base_model": base, **header}
        if not readme.is_file():
            advice = reasoning_advice(reasoning)
            body = "\n# Harness Adapter\n\nLoRA adapter trained and verified with Actuator.\n" + (
                f"\n{advice}\n" if advice else ""
            )
    tags = [str(t) for t in header.get("tags")] if isinstance(header.get("tags"), list) else []
    header["tags"] = list(dict.fromkeys([*tags, "harness-adapter"]))
    header["trained_reasoning"] = normalize_reasoning(reasoning)
    readme.write_text(
        f"---\n{yaml.safe_dump(header, sort_keys=False).strip()}\n---\n{body}", encoding="utf-8"
    )


def write_harness_bundle(
    out_dir: Path | str,
    *,
    adapter_dir: Path | None,
    harness_patch: HarnessPatchArtifact | None,
    verifiers_manifest: Mapping[str, Any],
    verdict: HarnessVerdictReport | None,
    receipt_path: Path | None = None,
    acl_scope: str = "org",
    trained_reasoning: Mapping[str, Any] | None = None,
) -> Path:
    """Put an adapter, a harness patch, or both into ``<out_dir>/bundle``, sealed with digests."""
    from actuator.recipes.stages import validate_acl_scope

    scope = validate_acl_scope(acl_scope)
    receipt = None if receipt_path is None else Path(receipt_path).expanduser()
    reasoning = trained_reasoning
    if reasoning is None:
        recorded = ([verdict.trained_reasoning] if verdict is not None else []) + (
            [(read_json(receipt) or {}).get("trained_reasoning")] if receipt is not None else []
        )
        reasoning = next(filter(reasoning_known, recorded), None)
    reasoning = normalize_reasoning(reasoning)

    bundle = Path(out_dir).expanduser() / "bundle"
    adapter = None if adapter_dir is None else Path(adapter_dir).expanduser()
    patch = None if harness_patch is None else Path(harness_patch.patch_dir).expanduser()
    given = [p.resolve() for p in (adapter, patch, receipt) if p is not None and p.exists()]
    if bundle.exists() and not any(p.is_relative_to(bundle.resolve()) for p in given):
        shutil.rmtree(bundle)
    (bundle / "verifiers").mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "training.log")
    if adapter is not None:
        if not adapter.is_dir():
            raise FileNotFoundError(f"adapter_dir does not exist or is not a directory: {adapter}")
        shutil.copytree(adapter, bundle / "adapter", dirs_exist_ok=True, ignore=ignore)
        _tag_adapter(bundle / "adapter", reasoning)
    if patch is not None:
        (bundle / "harness_patch").mkdir(exist_ok=True)
        if patch.is_dir():
            shutil.copytree(patch, bundle / "harness_patch", dirs_exist_ok=True, ignore=ignore)
        _write_json(bundle / "harness_patch/patch_metadata.json", harness_patch.to_dict())
        (bundle / "harness_patch/patch.diff").write_text(harness_patch.diff_text, encoding="utf-8")
    _write_json(bundle / "verifiers/manifest.json", dict(verifiers_manifest))
    if verdict is not None:
        _write_json(bundle / "verdict.json", verdict.to_dict())
    if receipt is not None:
        if not receipt.is_file():
            raise FileNotFoundError(f"receipt_path does not exist: {receipt}")
        shutil.copyfile(receipt, bundle / "receipt.json")

    kinds = {(True, False): "model", (False, True): "harness_patch"}
    keys = (
        "primary_metric",
        "verdict",
        "k_attempts",
        "n_test",
        "infra_errors",
        "reasoning_warning",
    )
    rates = ("base_avg_at_k", "candidate_avg_at_k", "delta_avg_at_k")
    summary = (
        None
        if verdict is None
        else {
            **{n: getattr(verdict, n) for n in keys},
            **{n: round(getattr(verdict, n), 4) for n in rates},
            "ci_95": [round(verdict.ci_95_low, 4), round(verdict.ci_95_high, 4)],
        }
    )
    manifest = {
        "schema": "actuator.harness_bundle/v1",
        "artifact_kind": kinds.get((adapter is not None, patch is not None), "bundle"),
        "acl_scope": scope,
        "has_adapter": adapter is not None,
        "has_harness_patch": patch is not None,
        "has_verdict": verdict is not None,
        "has_receipt": receipt is not None,
        "trained_reasoning": reasoning,
        "verdict_summary": summary,
    }
    seal_tree(bundle, manifest)
    return bundle


def read_trained_reasoning(path: Path | str) -> dict[str, Any] | None:
    """How a bundle, run or adapter was trained to think, from its manifest, receipt or card."""
    root = Path(path).expanduser()
    root = root.parent if root.is_file() else root
    files = [
        root / n for n in ("bundle_manifest.json", "bundle/bundle_manifest.json", "receipt.json")
    ]
    if root.name == "adapter":
        files.append(root.parent / "bundle_manifest.json")
    records = [read_json(f) or {} for f in files]
    for readme in (root / "README.md", root / "adapter/README.md"):
        try:
            header = _card(readme)[0] or {}
        except (OSError, UnicodeDecodeError):
            continue
        if isinstance(header.get("trained_reasoning"), dict):
            records.append(header)
    found = next((r for r in records if "trained_reasoning" in r), None)
    return None if found is None else normalize_reasoning(found["trained_reasoning"])


def verify_harness_bundle(bundle_dir: Path | str) -> tuple[bool, list[str]]:
    """Whether a bundle holds exactly the files its manifest lists, unchanged, and what is wrong."""
    from actuator.adapters.specialist.policy import BUNDLE_MANIFEST_SCHEMA

    sealed = open_sealed(Path(bundle_dir).expanduser())
    problems = [
        *sealed.problems,
        *(f"Unmanifested extra file in bundle: {e}" for e in sealed.extra),
    ]
    if sealed.manifest:
        given = sealed.manifest.get("bundle_sha256")
        bare = given is None and sealed.manifest.get("schema") == BUNDLE_MANIFEST_SCHEMA
        actual = files_digest(sealed.manifest["files"])
        if not bare and given != actual:
            problems.append(f"bundle_sha256 mismatch: expected {given}, got {actual}")
    return not problems, problems
