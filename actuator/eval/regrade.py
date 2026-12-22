"""``actuator eval RUN --regrade``: rescore a run's saved held-out answers with no model loaded."""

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
from actuator.eval.heldout import TRACES_FILENAME, HeldoutScore, block, by_group, compare, group_of
from actuator.eval.stats import ALPHA

__all__ = ["REGRADE_REPORT_FILENAME", "TRACES_FILENAME", "regrade_run", "render_regrade_report"]

REGRADE_REPORT_FILENAME = "regrade_verdict.json"
_NEEDS_A_MODEL = ("trl:", "rm:")
_NEEDS_A_SERVER = ("harbor:", "vf:", "openenv:")
_SCORED_WHAT = {
    "nll": "how well each model predicts the examples' own answers",
    "margin": "how strongly each model prefers the chosen answer to the rejected one",
    "pairwise_accuracy": "how often the reward model ranks the chosen answer first",
    "task_reward": "tasks played in their containers and scored by their own tests",
}
_CHECKERS = (
    "a built-in environment (env:math-verify, env:python-exec, ...), a probe pack (gsm8k-mini), "
    "judge:<model>, rubric:<file>@<model>, or path/to/file.py:function"
)
_GATE_WORD = {
    "improved": "held",
    "inconclusive": "held",
    "regressed": "regressed",
    "insufficient": "indeterminate",
}
_SAID = {
    "improved": "better",
    "regressed": "worse",
    "inconclusive": "no clear change",
    "insufficient": "too few to tell",
}
_SOURCE = {
    "named": "",
    "reward": " (this run's own reward)",
    "environment": " (this run's environment)",
}


def _receipt(run: Path) -> dict[str, Any] | None:
    path = run / RECEIPT
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            (
                f"{path} could not be read ({exc}), so this run's reward and verdict are "
                "unknown. Nothing was scored."
            )
        ) from exc
    if not isinstance(doc, dict):
        raise ActuatorRefusal(f"{path} is not a run's receipt. Nothing was scored.")
    return doc


def _no_answers(run: Path, receipt: Mapping[str, Any] | None) -> ActuatorRefusal:
    if receipt is None:
        return ActuatorRefusal(
            f"{run} holds neither saved answers ({TRACES_FILENAME}) nor a receipt: point "
            f"--regrade at the folder of a finished run. Nothing was scored."
        )
    held = receipt.get("heldout")
    if not isinstance(held, Mapping):
        return ActuatorRefusal(
            (
                "This run made no check on held-back examples, so it saved no answers to "
                "score again. Nothing was scored."
            )
        )
    metric = held.get("metric")
    if metric != "reward":
        what = _SCORED_WHAT.get(str(metric), f"{metric}")
        return ActuatorRefusal(
            f"This run's check on held-back examples scored {what}, not answers the model wrote, "
            f"so there are no answers to score again. --regrade scores the answers of a run judged "
            f"by a reward (GRPO and other training on prompts alone). Nothing was scored."
        )
    return ActuatorRefusal(
        "This run did not save the answers to every held-back example (runs made before "
        "Actuator saved them do not), so they cannot be scored again; scoring the few examples "
        "its receipt shows would judge part of the check. Train it again to save them. Nothing was scored."
    )


def _incomplete(path: Path, detail: str) -> ActuatorRefusal:
    return ActuatorRefusal(
        f"The saved answers in {path} are not this run's whole check ({detail}), so scoring "
        f"them again would judge part of it. Train the run again to save them whole. Nothing was scored."
    )


def _traces(path: Path, held: Mapping[str, Any] | None) -> tuple[list[dict[str, Any]], int]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ActuatorRefusal(
            f"{path} could not be read ({exc.strerror or exc}). Nothing was scored."
        ) from exc
    from actuator.data.jsonl import iter_jsonl_lines_numbered

    traces: list[dict[str, Any]] = []
    for number, line in iter_jsonl_lines_numbered(text):
        try:
            entry = json.loads(line)
        except ValueError:
            raise _incomplete(path, f"line {number} is not JSON") from None
        if not isinstance(entry, dict):
            raise _incomplete(path, f"line {number} is not an example")
        traces.append(entry)
    if not traces:
        raise _incomplete(path, "it holds no examples")
    total = traces[0].get("total")
    samples = traces[0].get("samples")
    if not (isinstance(total, int) and isinstance(samples, int) and total >= 1 and samples >= 1):
        raise _incomplete(path, "it does not say how many examples and answers it holds")
    if len(traces) != total:
        raise _incomplete(path, f"it holds {len(traces)} of the {total} examples the check judged")
    for idx, entry in enumerate(traces):
        if (entry.get("index"), entry.get("total"), entry.get("samples"), entry.get("metric")) != (
            idx,
            total,
            samples,
            "reward",
        ):
            raise _incomplete(path, f"example {idx + 1} does not follow from the ones before it")
        for side in ("base_samples", "trained_samples"):
            answers = entry.get(side)
            if not (
                isinstance(answers, list)
                and len(answers) == samples
                and all(isinstance(a, str) for a in answers)
            ):
                raise _incomplete(path, f"example {idx + 1} is missing answers")
        if not isinstance(entry.get("row"), dict):
            raise _incomplete(path, f"example {idx + 1} is missing its columns")
    if held is not None:
        judged = int(held.get("n") or 0) + int(held.get("unscored") or 0)
        if judged != total:
            raise _incomplete(
                path, f"the receipt says the check judged {judged} examples, and it holds {total}"
            )
    return traces, samples


def _checker(verifier: str | None, receipt: Mapping[str, Any] | None) -> tuple[str, str]:
    if verifier is not None and verifier.strip():
        return verifier.strip(), "named"
    run = receipt.get("run") if receipt is not None else None
    run = run if isinstance(run, Mapping) else {}
    for key in ("reward", "environment"):
        val = run.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip(), key
    raise ActuatorRefusal(
        f"This run's receipt does not record the reward its check scored with, so name the "
        f"checker to score the answers with: --verifier SPEC, {_CHECKERS}. Nothing was scored."
    )


def _rubric(spec: str) -> list[Callable[..., Any]]:
    from actuator.probes.rubrics import RubricJudge, load_rubric_spec

    body = spec.removeprefix("rubric:").strip()
    path_text = body
    model = ""
    if "@" in body and not Path(body).expanduser().is_file():
        path_text, model = (part.strip() for part in body.rsplit("@", 1))
    path = Path(path_text).expanduser()
    try:
        rubric = load_rubric_spec(path)
        if not model:
            text = path.read_text(encoding="utf-8")
            try:
                declared = json.loads(text)
            except ValueError:
                import yaml

                declared = yaml.safe_load(text)
            found = declared.get("judge_model") or declared.get("model")
            model = found.strip() if isinstance(found, str) else ""
    except (OSError, ValueError, TypeError) as exc:
        raise ActuatorRefusal(
            f"--verifier {spec}: the rubric file could not be read ({exc}). Nothing was scored."
        ) from exc
    if not model:
        raise ActuatorRefusal(
            f"--verifier {spec}: a rubric is judged by a model, and none is named. Name it after "
            f"the file (rubric:{path_text}@<model>, for example @ollama/qwen3:8b) or as judge_model in the file. Nothing was scored."
        )
    return [RubricJudge(rubric, model=model).as_reward_func()]


def _functions(
    spec: str, source: str, rows: list[dict[str, Any]], answers: int
) -> tuple[list[Callable[..., Any]], list[float] | None]:
    if spec.startswith("rubric:"):
        return _rubric(spec), None
    from actuator.probes.reward import _entries, reward_functions, spec_problem

    whose = "The checker" if source == "named" else "This run's reward"
    try:
        entries = _entries(spec)
    except ValueError as exc:
        raise ActuatorRefusal(f"{whose} {spec}: {exc}. Nothing was scored.") from exc
    for entry, _weight in entries:
        if entry.startswith(_NEEDS_A_MODEL + _NEEDS_A_SERVER) or (
            source == "environment" and not entry.startswith("env:")
        ):
            need = (
                "TRL, which loads PyTorch"
                if entry.startswith("trl:")
                else "a reward model loaded with PyTorch"
                if entry.startswith("rm:")
                else "its environment running (a server, containers or the environment's code)"
            )
            raise ActuatorRefusal(
                f"{whose} {entry} needs {need}, and scoring saved answers loads no model and "
                f"starts nothing. Name a checker that runs on its own with --verifier: {_CHECKERS}. Nothing was scored."
            )
    problem = spec_problem(spec)
    if problem is not None:
        raise ActuatorRefusal(
            f"{whose} {spec}: {problem.removeprefix('transform.reward: ')} Nothing was scored."
        )
    if source != "named":
        from actuator.recipes.pipeline import _outside_judges

        outside = _outside_judges(spec)
        if outside:
            raise ActuatorRefusal(
                f"This run's reward asks {', '.join(outside)}, a service outside this computer "
                f"that is paid by the call, and scoring the saved answers again asks it "
                f"{2 * answers} more times. To do that, name it: --verifier {spec}. Nothing was scored."
            )
    try:
        return reward_functions(spec, rows)
    except ActuatorRefusal:
        raise
    except Exception as exc:
        raise ActuatorRefusal(
            f"{whose} {spec} could not be set up ({type(exc).__name__}: {exc}). Nothing was scored."
        ) from exc


def _ignore(*args: Any, **kwargs: Any) -> None:
    return None


def _call(func: Callable[..., Any], spec: str, count: int, **kwargs: Any) -> list[Any]:
    try:
        params = inspect.signature(func).parameters.values()
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
            names = {p.name for p in params}
            kwargs = {k: v for k, v in kwargs.items() if k in names}
    except (TypeError, ValueError):
        pass
    try:
        scores = func(**kwargs)
        if inspect.isawaitable(scores):
            scores = asyncio.run(scores)
    except ActuatorRefusal:
        raise
    except Exception as exc:
        raise ActuatorRefusal(
            f"The checker {spec} failed while scoring the saved answers ({type(exc).__name__}: {exc}). "
            f"Fix it, or name another with --verifier. Nothing was scored."
        ) from exc
    if not isinstance(scores, Sequence) or isinstance(scores, (str, bytes)) or len(scores) != count:
        got = len(scores) if isinstance(scores, Sequence) else type(scores).__name__
        raise ActuatorRefusal(
            (
                f"The checker {spec} gave {got} scores for {count} answers; it must give one "
                "per answer. Nothing was scored."
            )
        )
    return list(scores)


def _score(
    funcs: Sequence[Callable[..., Any]],
    weights: Sequence[float] | None,
    spec: str,
    rows: list[dict[str, Any]],
    answers: list[str],
) -> list[float | None]:
    prompts = [row.get("prompt", "") for row in rows]
    first = prompts[0] if prompts else None
    completions: list[Any] = (
        [[{"role": "assistant", "content": t}] for t in answers]
        if isinstance(first, list) and first and isinstance(first[0], dict) and "role" in first[0]
        else list(answers)
    )
    columns = {
        k: [row.get(k) for row in rows]
        for k in dict.fromkeys(k for row in rows for k in row)
        if k not in ("prompt", "completion", "completion_ids")
    }
    totals: list[float | None] = [0.0] * len(rows)
    for func, weight in zip(funcs, weights or [1.0] * len(funcs), strict=True):
        scores = _call(
            func,
            spec,
            len(rows),
            prompts=prompts,
            completions=completions,
            completion_ids=[[] for _ in rows],
            log_extra=_ignore,
            log_metric=_ignore,
            **columns,
        )
        for idx, score in enumerate(scores):
            if score is None or totals[idx] is None:
                continue
            try:
                val = float(score)
            except (TypeError, ValueError):
                raise ActuatorRefusal(
                    (
                        f"The checker {spec} gave {score!r} for an answer, which is not a "
                        "number. Nothing was scored."
                    )
                ) from None
            totals[idx] = totals[idx] + float(weight) * val if math.isfinite(val) else None
    return totals


def _per_example(scores: list[float | None], samples: int) -> tuple[float | None, ...]:
    return tuple(
        math.fsum(scored) / samples if len(scored) == samples else None
        for start in range(0, len(scores), samples)
        for scored in ([s for s in scores[start : start + samples] if s is not None],)
    )


def _sentence(held: Mapping[str, Any], alpha: float) -> str | None:
    from actuator.audit.narrate import plain_heldout

    return (
        plain_heldout(held, alpha=alpha)
        if all(k in held for k in ("metric", "n", "better", "worse", "ties"))
        else None
    )


def regrade_run(
    run_dir: Path | str,
    *,
    verifier: str | None = None,
    group_col: str = "eval_name",
    alpha: float = ALPHA,
    write_report: bool = True,
) -> dict[str, Any]:
    """Rescore ``run_dir``'s saved held-out reward answers with ``verifier`` (no model loaded)."""
    started = time.perf_counter()
    run = Path(run_dir).expanduser()
    if run.is_file() and run.name in (TRACES_FILENAME, RECEIPT):
        run = run.parent
    if not run.is_dir():
        raise ActuatorRefusal(
            (
                f"{run}: no such run folder. Point --regrade at the folder a run wrote (it "
                f"holds {RECEIPT}). Nothing was scored."
            )
        )
    group_col = (
        group_col.strip() if isinstance(group_col, str) and group_col.strip() else "eval_name"
    )
    receipt = _receipt(run)
    held = receipt.get("heldout") if receipt is not None else None
    held = held if isinstance(held, Mapping) else None
    path = run / TRACES_FILENAME
    if not path.is_file() or (
        receipt is not None and (held is None or held.get("metric") != "reward")
    ):
        raise _no_answers(run, receipt)
    traces, samples = _traces(path, held)
    spec, source = _checker(verifier, receipt)
    rows = [entry["row"] for entry in traces]
    asked = [row for row in rows for _ in range(samples)]
    funcs, weights = _functions(spec, source, asked, len(asked))
    base = HeldoutScore(
        "reward",
        _per_example(
            _score(funcs, weights, spec, asked, [a for t in traces for a in t["base_samples"]]),
            samples,
        ),
    )
    trained = HeldoutScore(
        "reward",
        _per_example(
            _score(funcs, weights, spec, asked, [a for t in traces for a in t["trained_samples"]]),
            samples,
        ),
    )
    overall = compare(base, trained, alpha=alpha)
    subgroups = by_group(rows, base, trained, group_col=group_col, alpha=alpha)

    run_reward = ((receipt or {}).get("run") or {}).get("reward")
    matches: dict[str, int] | None = None
    if isinstance(run_reward, str) and spec == run_reward.strip():
        compared = [
            (e.get("base_score"), e.get("trained_score"), b, t)
            for e, b, t in zip(traces, base.values, trained.values)
            if None not in (e.get("base_score"), e.get("trained_score"), b, t)
        ]
        matches = {
            "compared": len(compared),
            "same": sum(
                1
                for b0, t0, b1, t1 in compared
                if math.isclose(b0, b1, abs_tol=1e-9) and math.isclose(t0, t1, abs_tol=1e-9)
            ),
        }
    gate_alpha = ((receipt or {}).get("ship_gate") or {}).get("alpha", ALPHA)
    report: dict[str, Any] = {
        "run_dir": str(run),
        "trace_source": str(path),
        "verifier": spec,
        "verifier_source": source,
        "metric": "reward",
        "n": len(traces),
        "samples": samples,
        "group_col": group_col,
        "alpha": float(alpha),
        "overall": overall,
        "subgroups": subgroups,
        "summary": _sentence(
            block(base, trained, verdict=_GATE_WORD[overall["verdict"]], shown=(), alpha=alpha),
            alpha,
        ),
        "run_summary": None if held is None else _sentence(held, float(gate_alpha)),
        "matches_run": matches,
        "per_row": [
            {
                "index": e["index"],
                group_col: group_of(e["row"], group_col),
                "base_score": b,
                "trained_score": t,
            }
            for e, b, t in zip(traces, base.values, trained.values)
        ],
        "elapsed_seconds": round(time.perf_counter() - started, 4),
    }
    if write_report:
        target = run / REGRADE_REPORT_FILENAME
        report["report_path"] = str(target)
        try:
            target.write_text(
                json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            raise ActuatorRefusal(
                f"The answers were scored again, and the report could not be saved to {target} "
                f"({exc.strerror or exc}). Make the run's folder writable and run it again."
            ) from exc
    return report


def _number(value: Any, *, signed: bool = False) -> str:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "-"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def _chance(value: Any) -> str:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "-"
    return "<0.0001" if value < 1e-4 else f"{value:.4f}"


def render_regrade_report(report: Mapping[str, Any]) -> list[str]:
    """Format a regrade report (:func:`regrade_run`) in plain lines for the terminal."""
    samples = int(report.get("samples") or 1)
    answers = "1 answer" if samples == 1 else f"{samples} answers"
    took = float(report.get("elapsed_seconds") or 0.0)
    lines = [
        f"Scored again with {report.get('verifier')}{_SOURCE.get(str(report.get('verifier_source')), '')}: "
        f"{report.get('n')} held-back examples, {answers} each from the original and the trained "
        f"model, no model loaded ({'under 0.01' if took < 0.01 else f'{took:.2f}'} s).",
    ]
    if report.get("summary"):
        lines.append(f"  Now:     {report['summary']}")
    if report.get("run_summary"):
        lines.append(f"  The run: {report['run_summary']}")
    matches = report.get("matches_run")
    if isinstance(matches, Mapping):
        lines.append(
            (
                f"  The new scores match the run's own on {matches.get('same')} of "
                f"{matches.get('compared')} examples."
            )
        )
    group_col = str(report.get("group_col") or "eval_name")
    groups = report.get("subgroups")
    named = [
        (str(k), v)
        for k, v in (groups.items() if isinstance(groups, Mapping) else ())
        if isinstance(v, Mapping)
    ]
    rows = [("All examples", report.get("overall") or {}), *((f"  {k}", v) for k, v in named)]
    width = max(len(name) for name, _ in rows)
    lines += [
        "",
        f"  {'':<{width}}  {'Examples':>8}  {'Original':>8}  {'Trained':>7}  {'Change':>7}  "
        f"{'Better':>6}  {'Worse':>5}  {'Same':>4}  {'Chance':>7}  Verdict",
    ]
    for position, (name, stats) in enumerate(rows):
        if position == 1:
            lines.append(f"  By {group_col}:")
        verdict = str(stats.get("verdict"))
        said = (
            "the same on every one"
            if verdict == "inconclusive" and not (stats.get("better") or stats.get("worse"))
            else _SAID.get(verdict, verdict)
        )
        lines.append(
            f"  {name:<{width}}  {int(stats.get('scored_n') or 0):>8}  "
            f"{_number(stats.get('base_mean')):>8}  {_number(stats.get('trained_mean')):>7}  "
            f"{_number(stats.get('delta'), signed=True):>7}  {int(stats.get('better') or 0):>6}  "
            f"{int(stats.get('worse') or 0):>5}  {int(stats.get('ties') or 0):>4}  "
            f"{_chance(stats.get('p_value')):>7}  {said}"
        )
    lines.append(
        "  Original and Trained are each model's mean score; Chance is how likely a difference "
        "this large would be if training had changed nothing (the test the run's verdict uses)."
    )
    unscored = int((report.get("overall") or {}).get("unscored_n") or 0)
    if unscored:
        lines.append(
            f"  {unscored} examples could not be scored on one side or both and are left out."
        )
    if not named and group_col != "eval_name":
        lines.append(f"  The examples do not fall into two or more groups by {group_col}.")
    if report.get("report_path"):
        lines += ["", f"  Saved: {report['report_path']}"]
    return lines
