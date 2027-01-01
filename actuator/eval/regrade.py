"""``actuator eval RUN --regrade``: score a run's saved held-out answers again, no model loaded."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.audit.receipt import RECEIPT_FILENAME as RECEIPT
from actuator.errors import ActuatorRefusal
from actuator.eval import heldout
from actuator.eval.heldout import TRACES_FILENAME, HeldoutScore
from actuator.eval.spec import _read_jsonl_rows
from actuator.eval.stats import ALPHA
from actuator.probes import reward

REGRADE_REPORT_FILENAME = "regrade_verdict.json"
_SCORED_WHAT = {
    "nll": "how well each model predicts the examples' own answers",
    "margin": "how strongly each model prefers the chosen answer to the rejected one",
    "pairwise_accuracy": "how often the reward model ranks the chosen answer first",
    "task_reward": "tasks played in their containers and scored by their own tests",
}
_NEEDS = {
    "trl:": "TRL, which loads PyTorch",
    "rm:": "a reward model loaded with PyTorch",
    **dict.fromkeys(("harbor:", "vf:", "openenv:"), "its environment running"),
}
_CHECKERS = (
    "env:math-verify, env:python-exec, a probe pack, judge:<model>, rubric:<file>@<model>, "
    "or file.py:fn"
)
_VERDICTS = {
    "improved": ("held", "better"),
    "regressed": ("regressed", "worse"),
    "inconclusive": ("held", "no clear change"),
    "insufficient": ("indeterminate", "too few to tell"),
}
_SOURCE = {"reward": " (this run's own reward)", "environment": " (this run's environment)"}
Scorers = list[tuple[Callable[..., Any], float]]


def _refusal(message: str) -> ActuatorRefusal:
    return ActuatorRefusal(f"{message} Nothing was scored.")


def _traces(path: Path, held: Mapping[str, Any] | None) -> tuple[list[dict[str, Any]], int]:
    def incomplete(detail: str) -> ActuatorRefusal:
        return _refusal(
            f"The saved answers in {path} are incomplete ({detail}). Train the run again to save them whole."
        )

    try:
        rows = [row for _, row in _read_jsonl_rows(path.read_text(encoding="utf-8"), source=path)]
    except OSError as exc:
        raise _refusal(f"{path} could not be read ({exc.strerror or exc}).") from exc
    except ActuatorRefusal as exc:
        raise incomplete(str(exc)) from None
    if not rows:
        raise incomplete("it holds no examples")
    total, samples = (rows[0].get(k) for k in ("total", "samples"))
    if not (isinstance(total, int) and isinstance(samples, int) and total >= 1 and samples >= 1):
        raise incomplete("it does not declare total and samples")
    if len(rows) != total:
        raise incomplete(f"it holds {len(rows)} of {total} examples")
    for idx, entry in enumerate(rows):
        if any(
            entry.get(k) != v
            for k, v in (
                ("index", idx),
                ("total", total),
                ("samples", samples),
                ("metric", "reward"),
            )
        ):
            raise incomplete(f"example {idx + 1} does not follow from the ones before it")
        for side in ("base_samples", "trained_samples"):
            said = entry.get(side)
            if not (
                isinstance(said, list)
                and len(said) == samples
                and all(isinstance(t, str) for t in said)
            ):
                raise incomplete(f"example {idx + 1} is missing answers")
        if not isinstance(entry.get("row"), dict):
            raise incomplete(f"example {idx + 1} is missing its columns")
    judged = total if held is None else sum(int(held.get(k) or 0) for k in ("n", "unscored"))
    if judged != total:
        raise incomplete(f"receipt says {judged} examples, file holds {total}")
    return rows, samples


def _checker(verifier: str | None, receipt: Mapping[str, Any]) -> tuple[str, str]:
    if verifier and verifier.strip():
        return verifier.strip(), "named"
    run = receipt.get("run")
    for key in ("reward", "environment"):
        spec = run.get(key) if isinstance(run, Mapping) else None
        if isinstance(spec, str) and spec.strip():
            return spec.strip(), key
    raise _refusal(f"This run's receipt records no reward; pass --verifier SPEC ({_CHECKERS}).")


def _rubric(spec: str) -> Scorers:
    from actuator.probes.rubrics import RubricJudge, load_rubric_spec, read_rubric_file

    named = spec.removeprefix("rubric:").strip()
    model = ""
    if "@" in named and not Path(named).expanduser().is_file():
        named, model = (part.strip() for part in named.rsplit("@", 1))
    path = Path(named).expanduser()
    try:
        rubric = load_rubric_spec(path)
        if not model:
            found = read_rubric_file(path).get("judge_model") or read_rubric_file(path).get("model")
            model = found.strip() if isinstance(found, str) else ""
    except (OSError, ValueError, TypeError) as exc:
        raise _refusal(f"--verifier {spec}: rubric file could not be read ({exc}).") from exc
    if not model:
        raise _refusal(
            f"--verifier {spec}: name a judge model (rubric:{named}@<model> or judge_model in file)."
        )
    return [(RubricJudge(rubric, model=model).as_reward_func(), 1.0)]


def _scorers(spec: str, source: str, rows: list[dict[str, Any]]) -> Scorers:
    from actuator.recipes.pipeline import _outside_judges

    if spec.startswith("rubric:"):
        return _rubric(spec)
    whose = "The checker" if source == "named" else "This run's reward"
    try:
        entries = reward._entries(spec)
    except ValueError as exc:
        raise _refusal(f"{whose} {spec}: {exc}.") from exc
    for entry, _ in entries:
        need = next((val for prefix, val in _NEEDS.items() if entry.startswith(prefix)), None)
        if source == "environment" and not entry.startswith("env:"):
            need = need or _NEEDS["vf:"]
        if need:
            raise _refusal(
                f"{whose} {entry} needs {need}; pass a standalone --verifier ({_CHECKERS})."
            )
    problem = reward.spec_problem(spec)
    if problem is not None:
        raise _refusal(f"{whose} {spec}: {problem.removeprefix('transform.reward: ')}")
    outside = _outside_judges(spec) if source != "named" else []
    if outside:
        raise _refusal(
            f"This run's reward calls external paid judge {', '.join(outside)} ({2 * len(rows)} calls); "
            f"pass --verifier {spec} explicitly to confirm."
        )
    try:
        functions, weights = reward.reward_functions(spec, rows)
    except ActuatorRefusal:
        raise
    except Exception as exc:
        raise _refusal(
            f"{whose} {spec} could not be set up ({type(exc).__name__}: {exc})."
        ) from exc
    return list(zip(functions, weights or [1.0] * len(functions), strict=True))


def _ignore(*_args: Any, **_kwargs: Any) -> None:
    return None


def _call(function: Callable[..., Any], spec: str, columns: dict[str, Any]) -> list[Any]:
    count = len(columns["prompts"])
    try:
        takes = inspect.signature(function).parameters
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in takes.values()):
            columns = {k: v for k, v in columns.items() if k in takes}
        scores = function(**columns)
        if inspect.isawaitable(scores):
            scores = asyncio.run(scores)
    except ActuatorRefusal:
        raise
    except Exception as exc:
        raise _refusal(f"The checker {spec} failed ({type(exc).__name__}: {exc}).") from exc
    if not (
        isinstance(scores, Sequence)
        and not isinstance(scores, (str, bytes))
        and len(scores) == count
    ):
        got = len(scores) if isinstance(scores, Sequence) else type(scores).__name__
        raise _refusal(f"The checker {spec} gave {got} scores for {count} answers.")
    return list(scores)


def _score(
    scorers: Scorers, spec: str, traces: Sequence[Mapping[str, Any]], side: str
) -> HeldoutScore:
    answers = [answer for entry in traces for answer in entry[side]]
    samples = traces[0]["samples"]
    rows = [entry["row"] for entry in traces for _ in range(samples)]
    prompts = [row.get("prompt", "") for row in rows]
    first = prompts[0]
    is_chat = isinstance(first, list) and bool(first) and "role" in first[0]
    own = {name for row in rows for name in row} - {"prompt", "completion", "completion_ids"}
    columns = {
        "prompts": prompts,
        "completions": [[{"role": "assistant", "content": t}] for t in answers]
        if is_chat
        else answers,
        "completion_ids": [[] for _ in rows],
        "log_extra": _ignore,
        "log_metric": _ignore,
        **{name: [row.get(name) for row in rows] for name in own},
    }
    totals: list[float | None] = [None] * len(rows)
    invalid = [False] * len(rows)
    try:
        entries = [spec] if spec.startswith("rubric:") else [e for e, _ in reward._entries(spec)]
    except ValueError:
        entries = []
    for idx, (function, weight) in enumerate(scorers):
        entry = entries[idx] if idx < len(entries) else ""
        is_judge = (
            entry.strip().lower().startswith(("judge:", "rubric:"))
            or getattr(function, "judge", None) is not None
            or getattr(function, "rubric_judge", None) is not None
            or str(getattr(function, "__name__", "") or "")
            .lower()
            .startswith(("judge:", "group_judge:", "rubric:"))
        )
        for index, score in enumerate(_call(function, spec, columns)):
            if score is None:
                if is_judge:
                    invalid[index] = True
                continue
            try:
                value = float(score)
            except (TypeError, ValueError):
                raise _refusal(f"The checker {spec} gave non-numeric score {score!r}.") from None
            if math.isfinite(value):
                prev = 0.0 if totals[index] is None else totals[index]
                totals[index] = prev + float(weight) * value
            elif is_judge:
                invalid[index] = True
    final = [None if bad else total for total, bad in zip(totals, invalid, strict=True)]
    groups = [final[start : start + samples] for start in range(0, len(final), samples)]
    return HeldoutScore(
        "reward",
        tuple(
            math.fsum(g) / samples if all(v is not None and math.isfinite(v) for v in g) else None
            for g in groups
        ),
    )


def _sentence(held: Mapping[str, Any]) -> str | None:
    from actuator.audit.narrate import plain_heldout

    return (
        plain_heldout(held) if {"metric", "n", "better", "worse", "ties"} <= held.keys() else None
    )


def regrade_run(
    run_dir: Path | str, *, verifier: str | None = None, group_col: str | None = None
) -> dict[str, Any]:
    """Score the answers saved in ``run_dir`` with ``verifier``, or with the run's own reward."""
    started = time.perf_counter()
    run = Path(run_dir).expanduser()
    if run.is_file() and run.name in (TRACES_FILENAME, RECEIPT):
        run = run.parent
    if not run.is_dir():
        raise _refusal(f"{run}: no such run folder.")
    group_col = (group_col or "").strip() or "eval_name"
    receipt_path = run / RECEIPT
    receipt: dict[str, Any] = {}
    if receipt_path.is_file():
        try:
            doc = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise _refusal(f"{receipt_path} could not be read ({exc}).") from exc
        if not isinstance(doc, dict):
            raise _refusal(f"{receipt_path} is not a run's receipt.")
        receipt = doc
    held = receipt.get("heldout") if isinstance(receipt.get("heldout"), Mapping) else None
    metric = held.get("metric") if held else None
    path = run / TRACES_FILENAME
    if not path.is_file() or (receipt and metric != "reward"):
        if not receipt:
            raise _refusal(f"{run} holds neither saved answers ({TRACES_FILENAME}) nor a receipt.")
        if held is None:
            raise _refusal(
                "This run made no check on held-back examples, so it saved no answers to score again."
            )
        if metric != "reward":
            what = _SCORED_WHAT.get(str(metric), metric)
            raise _refusal(
                f"This run's held-out check scored {what}, not generated answers; --regrade scores reward runs."
            )
        raise _refusal(
            "This run did not save answers for every held-back example. Train it again to save them."
        )
    traces, samples = _traces(path, held)
    spec, source = _checker(verifier, receipt)
    rows = [entry["row"] for entry in traces]
    scorers = _scorers(spec, source, [row for row in rows for _ in range(samples)])
    base, trained = (_score(scorers, spec, traces, f"{s}_samples") for s in ("base", "trained"))
    overall = heldout.compare(base, trained)
    now = heldout.block(base, trained, verdict=_VERDICTS[overall["verdict"]][0], shown=())
    own = (receipt.get("run") or {}).get("reward")
    matches = None
    if isinstance(own, str) and spec == own.strip():
        whole = [
            (e.get("base_score"), e.get("trained_score"), b, a)
            for e, b, a in zip(traces, base.values, trained.values)
            if None not in (e.get("base_score"), e.get("trained_score"), b, a)
        ]
        same = sum(
            math.isclose(ob, nb, abs_tol=1e-9) and math.isclose(ot, nt, abs_tol=1e-9)
            for ob, ot, nb, nt in whole
        )
        matches = {"compared": len(whole), "same": same}
    target = run / REGRADE_REPORT_FILENAME
    report: dict[str, Any] = {
        "run_dir": str(run),
        "trace_source": str(path),
        "verifier": spec,
        "verifier_source": source,
        "metric": "reward",
        "n": len(traces),
        "samples": samples,
        "group_col": group_col,
        "alpha": ALPHA,
        "overall": overall,
        "subgroups": heldout.by_group(rows, base, trained, group_col=group_col),
        "summary": _sentence(now),
        "run_summary": None if held is None else _sentence(held),
        "matches_run": matches,
        "per_row": [
            {
                "index": e["index"],
                group_col: heldout.group_of(e["row"], group_col),
                "base_score": b,
                "trained_score": a,
            }
            for e, b, a in zip(traces, base.values, trained.values)
        ],
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "report_path": str(target),
    }
    try:
        target.write_text(
            json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise ActuatorRefusal(
            f"Answers were scored, but {target} could not be written ({exc.strerror or exc})."
        ) from exc
    return report


def _table_row(name: str, found: Mapping[str, Any]) -> list[str]:
    def num(key: str, form: str = ".3f") -> str:
        val = found[key]
        return "-" if val is None or not math.isfinite(val) else format(val, form)

    said = _VERDICTS[found["verdict"]][1]
    if found["verdict"] == "inconclusive" and not (found["better"] or found["worse"]):
        said = "the same on every one"
    chance = "<0.0001" if found["p_value"] < 1e-4 else num("p_value", ".4f")
    return [
        name,
        str(found["scored_n"]),
        num("base_mean"),
        num("trained_mean"),
        num("delta", "+.3f"),
        *(str(found[k]) for k in ("better", "worse", "ties")),
        chance,
        said,
    ]


def render_regrade_report(report: Mapping[str, Any]) -> list[str]:
    samples = report["samples"]
    took = report["elapsed_seconds"]
    lines = [
        f"Scored again with {report['verifier']}{_SOURCE.get(report['verifier_source'], '')}: "
        f"{report['n']} held-back examples, {samples} answer{'s' * (samples != 1)} each, no model loaded "
        f"({'under 0.01' if took < 0.01 else format(took, '.2f')} s)."
    ]
    if report["summary"]:
        lines.append(f"  Now:     {report['summary']}")
    if report["run_summary"]:
        lines.append(f"  The run: {report['run_summary']}")
    matches = report["matches_run"]
    if matches:
        lines.append(
            f"  The new scores match the run's own on {matches['same']} of {matches['compared']} examples."
        )
    header = [
        "",
        "Examples",
        "Original",
        "Trained",
        " Change",
        "Better",
        "Worse",
        "Same",
        " Chance",
    ]
    groups = report["subgroups"]
    rows = [[*header, "Verdict"], _table_row("All examples", report["overall"])] + [
        _table_row(f"  {name}", found) for name, found in groups.items()
    ]
    width = max(len(row[0]) for row in rows)
    table = [
        f"  {name:<{width}}"
        + "".join(f"  {cell:>{len(t)}}" for t, cell in zip(header[1:], cells))
        + f"  {said}"
        for name, *cells, said in rows
    ]
    if groups:
        table.insert(2, f"  By {report['group_col']}:")
    lines += [
        "",
        *table,
        "  Original and Trained are mean scores; Chance is the p-value of the paired test.",
    ]
    if report["overall"]["unscored_n"]:
        lines.append(
            f"  {report['overall']['unscored_n']} examples could not be scored and are left out."
        )
    if not groups and report["group_col"] != "eval_name":
        lines.append(
            f"  The examples do not fall into two or more groups by {report['group_col']}."
        )
    return [*lines, "", f"  Saved: {report['report_path']}"]
