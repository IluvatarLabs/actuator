"""``actuator eval RUN --regrade``: a run's saved answers scored again, with no model loaded.

A run whose held-out check scores answers the model writes (the ``reward`` check: GRPO and the
other prompt-only methods) saves every answer both models wrote, one line per held-back example
(:data:`~actuator.eval.heldout.TRACES_FILENAME`, :func:`actuator.eval.heldout.save_heldout_traces`).
This scores those answers again, with the run's own reward as its receipt records it, or with
another checker (``--verifier``): a built-in environment (``env:<name>``), a built-in verifier
(``verifier:<name>``), a probe pack, an LLM judge (``judge:<model>``), a multi-criteria rubric
file (``rubric:<file>[@<model>]``, the rubric file training's veto rubric reads) or a function in
a Python file (``path/to/file.py:function``). Each is called as the held-out check calls the
run's reward (``adapters.trl.measure.grade``): the prompts, the answers (as chat turns for a chat
prompt), every other column of the examples, the functions' weighted sum per answer, a function's
``None`` adding nothing, an example's value the mean over its answers. The two models are judged
by the rule the run's own verdict is reached by (:func:`actuator.eval.heldout.compare`), on the
whole check and on each group of it (``--group-col``, default ``eval_name``).

Every example is scored, or nothing is: a run that did not save the answers to every example it
judged is refused rather than judged on part of its check. Rewards that need a model or a server
(``trl:``, ``rm:``, ``harbor:``, ``vf:``, ``openenv:``) are refused, naming ``--verifier``. A
reward that calls a paid judge outside this computer is called again only when ``--verifier``
names it. Stdlib (PyYAML for a YAML rubric file): no PyTorch, no model.
"""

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
from actuator.eval.heldout import (
    TRACES_FILENAME,
    HeldoutScore,
    block,
    by_group,
    compare,
    group_of,
)
from actuator.eval.stats import ALPHA

__all__ = [
    "REGRADE_REPORT_FILENAME",
    "TRACES_FILENAME",
    "regrade_run",
    "render_regrade_report",
]

REGRADE_REPORT_FILENAME = "regrade_verdict.json"
"""The last regrade's report (:func:`regrade_run`), in the run's folder."""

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


def _receipt(run: Path) -> dict[str, Any] | None:
    path = run / RECEIPT
    if not path.is_file():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"{path} could not be read ({exc}), so this run's reward and verdict are unknown. "
            f"Nothing was scored."
        ) from exc
    if not isinstance(document, dict):
        raise ActuatorRefusal(f"{path} is not a run's receipt. Nothing was scored.")
    return document


def _no_answers(run: Path, receipt: Mapping[str, Any] | None) -> ActuatorRefusal:
    """Why ``run`` has no answers to score again, in plain words."""
    if receipt is None:
        return ActuatorRefusal(
            f"{run} holds neither saved answers ({TRACES_FILENAME}) nor a receipt: point "
            f"--regrade at the folder of a finished run. Nothing was scored."
        )
    held = receipt.get("heldout")
    if not isinstance(held, Mapping):
        return ActuatorRefusal(
            "This run made no check on held-back examples, so it saved no answers to score "
            "again. Nothing was scored."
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
        "its receipt shows would judge part of the check. Train it again to save them. Nothing "
        "was scored."
    )


def _incomplete(path: Path, detail: str) -> ActuatorRefusal:
    return ActuatorRefusal(
        f"The saved answers in {path} are not this run's whole check ({detail}), so scoring "
        f"them again would judge part of it. Train the run again to save them whole. Nothing "
        f"was scored."
    )


def _traces(path: Path, held: Mapping[str, Any] | None) -> tuple[list[dict[str, Any]], int]:
    """Every line of ``path``, checked to be the whole check: as many examples as it says, in
    order, each with all its answers from both models and its columns, and as many as the
    receipt's held-out check judged; and the answers per example."""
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
    total, samples = traces[0].get("total"), traces[0].get("samples")
    if not (isinstance(total, int) and isinstance(samples, int) and total >= 1 and samples >= 1):
        raise _incomplete(path, "it does not say how many examples and answers it holds")
    if len(traces) != total:
        raise _incomplete(path, f"it holds {len(traces)} of the {total} examples the check judged")
    for index, entry in enumerate(traces):
        if (entry.get("index"), entry.get("total"), entry.get("samples"), entry.get("metric")) != (
            index, total, samples, "reward"
        ):
            raise _incomplete(path, f"example {index + 1} does not follow from the ones before it")
        for side in ("base_samples", "trained_samples"):
            answers = entry.get(side)
            if not (
                isinstance(answers, list)
                and len(answers) == samples
                and all(isinstance(answer, str) for answer in answers)
            ):
                raise _incomplete(path, f"example {index + 1} is missing answers")
        if not isinstance(entry.get("row"), dict):
            raise _incomplete(path, f"example {index + 1} is missing its columns")
    if held is not None:
        judged = int(held.get("n") or 0) + int(held.get("unscored") or 0)
        if judged != total:
            raise _incomplete(
                path, f"the receipt says the check judged {judged} examples, and it holds {total}"
            )
    return traces, samples


def _checker(verifier: str | None, receipt: Mapping[str, Any] | None) -> tuple[str, str]:
    """``(spec, source)``: the checker named, else the run's own reward as its receipt records
    it, else its built-in environment's; refused when there is neither."""
    if verifier is not None and verifier.strip():
        return verifier.strip(), "named"
    run = receipt.get("run") if receipt is not None else None
    run = run if isinstance(run, Mapping) else {}
    reward, environment = run.get("reward"), run.get("environment")
    if isinstance(reward, str) and reward.strip():
        return reward.strip(), "reward"
    if isinstance(environment, str) and environment.strip():  # refused unless built in (env:)
        return environment.strip(), "environment"
    raise ActuatorRefusal(
        f"This run's receipt does not record the reward its check scored with, so name the "
        f"checker to score the answers with: --verifier SPEC, {_CHECKERS}. Nothing was scored."
    )


def _rubric(spec: str) -> list[Callable[..., Any]]:
    """``rubric:<file>[@<model>]``: the multi-criteria judge on the rubric file training's veto
    rubric reads (``probes.rubrics.load_rubric_spec``), asked of ``<model>``, else of the file's
    own ``judge_model`` or ``model`` (as training reads it)."""
    from actuator.probes.rubrics import RubricJudge, load_rubric_spec

    body = spec.removeprefix("rubric:").strip()
    path_text, model = body, ""
    if "@" in body and not Path(body).expanduser().is_file():
        path_text, model = (part.strip() for part in body.rsplit("@", 1))
    path = Path(path_text).expanduser()
    try:
        rubric = load_rubric_spec(path)
        if not model:
            text = path.read_text(encoding="utf-8")
            try:  # as load_rubric_spec read it, which has: JSON, else YAML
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
            f"the file (rubric:{path_text}@<model>, for example @ollama/qwen3:8b) or as "
            f"judge_model in the file. Nothing was scored."
        )
    return [RubricJudge(rubric, model=model).as_reward_func()]


def _functions(
    spec: str, source: str, rows: list[dict[str, Any]], answers: int
) -> tuple[list[Callable[..., Any]], list[float] | None]:
    """The checker's functions and weights, as ``probes.reward.reward_functions`` builds a run's
    reward; refused, in plain words, where it needs a model or a server, or (not named) calls a
    paid judge outside this computer."""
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
                f"starts nothing. Name a checker that runs on its own with --verifier: "
                f"{_CHECKERS}. Nothing was scored."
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
                f"{2 * answers} more times. To do that, name it: --verifier {spec}. Nothing was "
                f"scored."
            )
    try:
        return reward_functions(spec, rows)
    except ActuatorRefusal:
        raise
    except Exception as exc:  # a reward file or pack that fails to load is the person's to fix
        raise ActuatorRefusal(
            f"{whose} {spec} could not be set up ({type(exc).__name__}: {exc}). Nothing was "
            f"scored."
        ) from exc


def _ignore(*args: Any, **kwargs: Any) -> None:
    return None


def _call(func: Callable[..., Any], spec: str, count: int, **kwargs: Any) -> list[Any]:
    """One function on every answer, given the keywords its signature takes (all of them where
    it takes ``**kwargs``, as TRL calls a reward); awaited where it is async."""
    try:
        parameters = inspect.signature(func).parameters.values()
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
            names = {p.name for p in parameters}
            kwargs = {key: value for key, value in kwargs.items() if key in names}
    except (TypeError, ValueError):  # no signature to read: give it everything
        pass
    try:
        scores = func(**kwargs)
        if inspect.isawaitable(scores):
            scores = asyncio.run(scores)
    except ActuatorRefusal:
        raise
    except Exception as exc:  # the checker's own failure, which the person can fix
        raise ActuatorRefusal(
            f"The checker {spec} failed while scoring the saved answers ({type(exc).__name__}: "
            f"{exc}). Fix it, or name another with --verifier. Nothing was scored."
        ) from exc
    if not isinstance(scores, Sequence) or isinstance(scores, (str, bytes)) or len(scores) != count:
        got = len(scores) if isinstance(scores, Sequence) else type(scores).__name__
        raise ActuatorRefusal(
            f"The checker {spec} gave {got} scores for {count} answers; it must give one per "
            f"answer. Nothing was scored."
        )
    return list(scores)


def _score(
    funcs: Sequence[Callable[..., Any]],
    weights: Sequence[float] | None,
    spec: str,
    rows: list[dict[str, Any]],
    answers: list[str],
) -> list[float | None]:
    """Each answer's score, as the held-out check grades one (``measure.grade``): the functions'
    weighted sum, a ``None`` adding nothing (TRL's ``nansum``); an answer a function gave a value
    that is not a finite number is not scored (``None``)."""
    prompts = [row.get("prompt", "") for row in rows]
    completions: list[Any] = list(answers)
    first = prompts[0] if prompts else None
    if isinstance(first, list) and first and isinstance(first[0], dict) and "role" in first[0]:
        completions = [[{"role": "assistant", "content": text}] for text in answers]  # TRL's form
    columns = {
        key: [row.get(key) for row in rows]
        for key in dict.fromkeys(key for row in rows for key in row)
        if key not in ("prompt", "completion", "completion_ids")
    }
    totals: list[float | None] = [0.0] * len(rows)
    for func, weight in zip(funcs, weights or [1.0] * len(funcs), strict=True):
        scores = _call(
            func,
            spec,
            len(rows),
            prompts=prompts,
            completions=completions,
            completion_ids=[[] for _ in rows],  # no token ids, as `actuator data filter` grades
            log_extra=_ignore,
            log_metric=_ignore,
            **columns,
        )
        for index, score in enumerate(scores):
            if score is None or totals[index] is None:
                continue
            try:
                value = float(score)
            except (TypeError, ValueError):
                raise ActuatorRefusal(
                    f"The checker {spec} gave {score!r} for an answer, which is not a number. "
                    f"Nothing was scored."
                ) from None
            totals[index] = (
                totals[index] + float(weight) * value if math.isfinite(value) else None
            )
    return totals


def _per_example(scores: list[float | None], samples: int) -> tuple[float | None, ...]:
    """An example's value: the mean over its answers; ``None`` unless every one was scored."""
    out: list[float | None] = []
    for start in range(0, len(scores), samples):
        scored = [score for score in scores[start : start + samples] if score is not None]
        out.append(math.fsum(scored) / samples if len(scored) == samples else None)
    return tuple(out)


def _sentence(held: Mapping[str, Any], alpha: float) -> str | None:
    """A held-out block as the receipt says it (``audit.narrate.plain_heldout``)."""
    from actuator.audit.narrate import plain_heldout

    if not all(key in held for key in ("metric", "n", "better", "worse", "ties")):
        return None
    return plain_heldout(held, alpha=alpha)


_GATE_WORD = {
    "improved": "held",
    "inconclusive": "held",
    "regressed": "regressed",
    "insufficient": "indeterminate",
}
"""A comparison's verdict (:func:`compare`) as the gate's check records it, which the receipt's
sentence reads (``narrate.heldout_outcome``)."""


def regrade_run(
    run_dir: Path | str,
    *,
    verifier: str | None = None,
    group_col: str = "eval_name",
    alpha: float = ALPHA,
    write_report: bool = True,
) -> dict[str, Any]:
    """Score the answers ``run_dir`` saved on its held-out check again, with ``verifier`` (else
    the run's own reward, as its receipt records it), and judge the two models on the whole check
    and on each group of it by ``group_col``, with no model loaded. Refused (an
    :class:`ActuatorRefusal` saying what happened and what to do) when the run did not save the
    answers to every example it judged, or the checker needs a model or a server.

    Returns a JSON-ready dict: ``run_dir``, ``trace_source`` (the answers file), ``verifier``
    (the checker's spec), ``verifier_source`` (``named``, or the run's own ``reward`` or
    ``environment``), ``metric`` (``reward``), ``n`` (examples), ``samples`` (answers per example
    from each model), ``group_col``, ``alpha``, ``overall`` and each of ``subgroups`` (by name;
    ``{}`` with fewer than two groups) a comparison (:func:`actuator.eval.heldout.compare`:
    ``n``, ``scored_n``, ``unscored_n``, ``base_mean``, ``trained_mean``, ``delta``, pass/fail
    values' ``base_pass`` and ``trained_pass``, ``better``, ``worse``, ``ties``, ``p_value``,
    ``p_one_sided``, ``p_two_sided``, ``test``, ``verdict``), ``summary`` (the whole check in one
    sentence, as the receipt words its own), ``run_summary`` (the run's own check, as its receipt
    words it; ``None`` without one), ``matches_run`` (with the run's own reward: ``{"compared",
    "same"}``, examples whose new values equal the run's on both sides; else ``None``),
    ``per_row`` (each example's ``index``, group and two new values), ``elapsed_seconds``, and
    with ``write_report`` ``report_path``, where the same dict is saved
    (:data:`REGRADE_REPORT_FILENAME`)."""
    started = time.perf_counter()
    run = Path(run_dir).expanduser()
    if run.is_file() and run.name in (TRACES_FILENAME, RECEIPT):
        run = run.parent
    if not run.is_dir():
        raise ActuatorRefusal(
            f"{run}: no such run folder. Point --regrade at the folder a run wrote (it holds "
            f"{RECEIPT}). Nothing was scored."
        )
    if not (isinstance(group_col, str) and group_col.strip()):
        group_col = "eval_name"
    group_col = group_col.strip()
    receipt = _receipt(run)
    held = receipt.get("heldout") if receipt is not None else None
    held = held if isinstance(held, Mapping) else None
    path = run / TRACES_FILENAME
    # A receipt whose check scored no written answers has none to score, whatever file sits here.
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
        pairs = [
            (entry.get("base_score"), entry.get("trained_score"), before, after)
            for entry, before, after in zip(traces, base.values, trained.values)
        ]
        compared = [p for p in pairs if None not in p]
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
                "index": entry["index"],
                group_col: group_of(entry["row"], group_col),
                "base_score": before,
                "trained_score": after,
            }
            for entry, before, after in zip(traces, base.values, trained.values)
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


_SAID = {
    "improved": "better",
    "regressed": "worse",
    "inconclusive": "no clear change",
    "insufficient": "too few to tell",
}
"""A comparison's verdict in a reader's words, as the receipt words them (``narrate``): a real
improvement, a real drop, too small to tell apart from chance, too few to tell."""

_SOURCE = {
    "named": "",
    "reward": " (this run's own reward)",
    "environment": " (this run's environment)",
}


def _number(value: Any, *, signed: bool = False) -> str:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "-"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def _chance(value: Any) -> str:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "-"
    return "<0.0001" if value < 1e-4 else f"{value:.4f}"


def render_regrade_report(report: Mapping[str, Any]) -> list[str]:
    """A regrade report (:func:`regrade_run`) in plain lines for the terminal."""
    samples = int(report.get("samples") or 1)
    answers = "1 answer" if samples == 1 else f"{samples} answers"
    took = float(report.get("elapsed_seconds") or 0.0)
    lines = [
        f"Scored again with {report.get('verifier')}"
        f"{_SOURCE.get(str(report.get('verifier_source')), '')}: "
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
            f"  The new scores match the run's own on {matches.get('same')} of "
            f"{matches.get('compared')} examples."
        )
    group_col = str(report.get("group_col") or "eval_name")
    groups = report.get("subgroups")
    named = [
        (str(name), stats)
        for name, stats in (groups.items() if isinstance(groups, Mapping) else ())
        if isinstance(stats, Mapping)
    ]
    rows = [("All examples", report.get("overall") or {})] + [
        (f"  {name}", stats) for name, stats in named
    ]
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
        said = _SAID.get(verdict, verdict)
        if verdict == "inconclusive" and not (stats.get("better") or stats.get("worse")):
            said = "the same on every one"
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
