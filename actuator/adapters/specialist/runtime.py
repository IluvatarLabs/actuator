"""The ``decision`` specialist: calibrated answers (``noul``, ``choice``, ``score``) to fixed
questions, from small heads that start at the frozen model's own zero-shot answer.

``actuator.decision`` and ``actuator.router`` open their bundles from here."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.adapters.specialist import policy as pol
from actuator.adapters.specialist.policy import ContractMismatch, IntegrityError
from actuator.adapters.specialist.router import open_router
from actuator.data.rows.splitting import names_of
from actuator.errors import ActuatorRefusal
from actuator.eval import stats
from actuator.recipes.traits import _as_mapping

log = logging.getLogger(__name__)

PROMPT_FORMAT = "actuator.decision@1"
MAX_QUESTIONS = 64
MIN_OPTIONS = 2
MAX_OPTIONS = 255
_ASK = "Respond with a single option label only.\n"
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
_LABELS = (*_LETTERS, *(f"@{i}" for i in range(200)))
_YES = ("true", "yes", "1")
_NO = ("false", "no", "0")


# Questions


def _is_seq(v: Any) -> bool:
    return isinstance(v, (list, tuple))


def normalize_question(name: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    """One question as ``{type, options, instructions, criteria}`` (plus a score's ``levels``)."""
    qn = str(name).strip()
    if not qn or "." in qn or len(qn) > 200:
        raise ActuatorRefusal(f"Decision question {name!r} must be 1..200 chars without '.'.")
    qt = str(raw.get("type") or "").strip().lower()
    qt = "noul" if qt in ("bool", "boolean", "yes_no") else qt
    crit = raw.get("criteria")
    out: dict[str, Any] = {"type": qt, "instructions": raw.get("instructions"), "criteria": crit}
    if qt == "noul":
        if crit is not None and not isinstance(crit, Mapping):
            raise ActuatorRefusal(f"Decision question {qn!r} (noul) criteria must be a mapping.")
        return {**out, "options": ["true", "false"]}
    if qt == "choice":
        named = isinstance(crit, Mapping)
        src = raw.get("options") or (list(crit) if named else None)
        opts = list(map(str, src)) if _is_seq(src) else []
        if not MIN_OPTIONS <= len(opts) <= MAX_OPTIONS or len(set(opts)) != len(opts):
            raise ActuatorRefusal(
                f"Decision choice {qn!r} needs {MIN_OPTIONS}..{MAX_OPTIONS} unique options."
            )
        text = {str(k): v for k, v in crit.items()} if named else {o: o for o in opts}
        return {**out, "options": opts, "criteria": text}
    if qt != "score":
        raise ActuatorRefusal(f"Invalid decision question type {raw.get('type')!r} for {qn!r}.")
    levels = raw.get("levels") or raw.get("options") or crit
    if not _is_seq(levels) or not MIN_OPTIONS <= len(levels) <= MAX_OPTIONS:
        raise ActuatorRefusal(f"Decision score {qn!r} needs {MIN_OPTIONS}..{MAX_OPTIONS} levels.")
    opts = list(map(str, levels))
    text = list(crit) if _is_seq(crit) else opts
    if len(set(opts)) != len(opts):
        opts = [str(i + 1) for i in range(len(opts))]
    return {**out, "options": opts, "levels": list(levels), "criteria": text}


def _question_of_values(values: Sequence[Any], what: str) -> dict[str, Any] | None:
    """The question whose answers are ``values``, or ``None`` when there is nothing to choose."""
    distinct = list(dict.fromkeys(values))
    if all(isinstance(v, bool) for v in values):
        return {"type": "noul", "instructions": f"Decide {what}."}
    if len(distinct) < MIN_OPTIONS:
        return None
    if all(pol.is_number(v) for v in values):
        return {"type": "score", "levels": distinct, "instructions": f"Score {what}."}
    return {
        "type": "choice",
        "options": list(map(str, distinct)),
        "instructions": f"Choose {what}.",
    }


def resolve_decision_questions(
    rows: Sequence[Mapping[str, Any]], configured: Mapping[str, Mapping[str, Any]] | None = None
) -> dict[str, dict[str, Any]]:
    """The recipe's questions, else the rows' own ``questions``, else inferred from answers."""
    raw: dict[str, Any] = dict(configured or {})
    if not raw:
        for row in rows:
            raw = {**(row.get("questions") or {}), **raw}
    if not raw:
        seen: dict[str, list[Any]] = {}
        for row in rows:
            for name, value in (row.get("expected_output") or {}).items():
                if value is not None:
                    seen.setdefault(name, []).append(value)
        for name, values in seen.items():
            if all(isinstance(v, bool) or (isinstance(v, float) and 0 <= v <= 1) for v in values):
                raw[name] = _question_of_values((True, False), name)
            else:
                whole = all(isinstance(v, int) and not isinstance(v, bool) for v in values)
                raw[name] = _question_of_values(
                    sorted(set(values) if whole else set(map(str, values))), name
                )
    raw = {name: spec for name, spec in raw.items() if spec}
    if not 1 <= len(raw) <= MAX_QUESTIONS:
        raise ActuatorRefusal(
            f"Decision recipe requires 1..{MAX_QUESTIONS} questions, found {len(raw)}."
        )
    return {str(name): normalize_question(name, spec) for name, spec in raw.items()}


def _questions_fingerprint(questions: Mapping[str, Mapping[str, Any]]) -> str:
    keys = ("type", "options", "instructions", "criteria")
    return pol.sha256_json({n: {k: q.get(k) for k in keys} for n, q in questions.items()})


def _encode_target(name: str, q: Mapping[str, Any], raw: Any) -> float:
    """The training target: a probability for ``noul``, else the option's index."""
    word = str(raw).strip().lower()
    if q["type"] == "noul":
        if pol.is_number(raw) and 0 <= raw <= 1:
            return float(raw)
        if word in (*_YES, *_NO):
            return float(word in _YES)
        raise ActuatorRefusal(f"Invalid noul label {raw!r} for {name!r}.")
    levels = q.get("levels") or q["options"]
    if q["type"] == "score" and not isinstance(raw, bool):
        same = [i for i, level in enumerate(levels) if _level(level) == _level(raw)]
        if same:
            return float(same[0])
    elif str(raw) in q["options"]:
        return float(q["options"].index(str(raw)))
    raise ActuatorRefusal(f"Invalid {q['type']} label {raw!r} for {name!r}; expected {levels}.")


def _level(v: Any) -> float | str:
    """A score level as its number when it has one."""
    try:
        return str(v) if isinstance(v, bool) else float(v)
    except (TypeError, ValueError):
        return str(v)


# Reading the frozen model


def render_decision_prompt(
    state: Any, name: str, q: Mapping[str, Any], label_tokens: Mapping[str, Any], *, twice: bool
) -> str:
    if isinstance(state, Mapping) and set(state) == {"messages"} and pol.is_chat(state["messages"]):
        state = state["messages"]
    plain = isinstance(state, str) or pol.is_chat(state)
    text = (
        pol.flatten_text(state)
        if plain
        else json.dumps(state, ensure_ascii=False, sort_keys=True, default=str)
    )
    crit = q.get("criteria")
    notes = crit if isinstance(crit, (list, tuple)) else [(crit or {}).get(o) for o in q["options"]]
    lines = []
    for label, option, note in zip(label_tokens["labels"], q["options"], notes, strict=False):
        said = f" — {note}" if note is not None and str(note) != option else ""
        lines.append(f"{label}) {option}{said}")
    ask = q.get("instructions")
    header = f"Question ({name}): {ask}" if ask else f"Question: {name}"
    again = f"\n\nInput (read again carefully):\n{text}" if twice else ""
    options = "\n".join(lines)
    ending = f"{_ASK}{label_tokens['answer_prefix']}"
    return f"Input:\n{text}{again}\n\n{header}\nOptions:\n{options}\n\n{ending}"


def _single_token_labels(tok: Any, count: int) -> dict[str, Any]:
    """Option labels that each encode as one distinct next token after ``answer_prefix``."""
    for pool in (_LABELS[:count], _LABELS):
        for prefix in ("Answer: ", "\nAnswer:\n", "Answer:"):
            stem = list(tok.encode(_ASK + prefix, add_special_tokens=False))
            found: dict[int, str] = {}
            for label in pool:
                ids = list(tok.encode(_ASK + prefix + label, add_special_tokens=False))
                if len(found) < count and ids[:-1] == stem:
                    found.setdefault(int(ids[-1]), label)
            if len(found) == count:
                labels = list(found.values())
                return {"answer_prefix": prefix, "labels": labels, "token_ids": list(found)}
    raise ActuatorRefusal(f"Tokenizer could not encode {count} single-token option labels.")


def _decision_ids(
    tok: Any, state: Any, name: str, q: Mapping[str, Any], cfg: Mapping[str, Any], limit: int
) -> list[int]:
    """The question's prompt, showing the input twice when ``read_twice_max_tokens`` allows."""
    label_tokens = cfg["label_tokens"][name]

    def encode(twice: bool) -> list[int]:
        text = render_decision_prompt(state, name, q, label_tokens, twice=twice)
        return list(tok.encode(text, add_special_tokens=True))

    ids = encode(False)
    if len(ids) <= int(cfg.get("read_twice_max_tokens") or 0):
        longer = encode(True)
        ids = longer if len(longer) <= limit else ids
    return ids[-limit:]


def _zero_shot(q: Mapping[str, Any], logits: Any, token_ids: Sequence[int]) -> Any:
    """The frozen model's own answer: its logits for the option labels (yes minus no)."""
    z = logits[list(token_ids)]
    return z[:1] - z[1:2] if q["type"] == "noul" else z


# Training


def _nll(kind: str, logits: Any, y: Any) -> Any:
    import torch.nn.functional as F

    if kind == "noul":
        target = y.to(logits)
        return F.binary_cross_entropy_with_logits(logits[:, 0], target, reduction="none")
    return F.cross_entropy(logits, y.long(), reduction="none")


def _ordinal_loss(kind: str, logits: Any, y: Any) -> Any:
    """Cross-entropy; a score adds the earth mover's distance between its ordered levels."""
    import torch

    loss = _nll(kind, logits, y).mean()
    if kind != "score":
        return loss
    truth = torch.arange(logits.shape[1], device=logits.device)[None] >= y.long()[:, None]
    return loss + 0.5 * ((logits.softmax(-1).cumsum(-1) - truth.float()) ** 2).mean()


def _probabilities(kind: str, logits: Any) -> Any:
    return (logits.sigmoid() if kind == "noul" else logits.softmax(-1)).cpu().numpy()


def _ratio(top: float, bottom: float) -> float:
    return float(round(top / bottom, 6)) if bottom else 0.0


def _best_threshold(probs: Any, truth: Any) -> dict[str, float]:
    """The yes/no cut with the best F1 (ties go to the one nearest 0.5)."""
    real = int(truth.sum())

    def score(cut: float) -> dict[str, float]:
        named = int((probs >= cut).sum())
        hit = int(((probs >= cut) & truth).sum())
        f1 = _ratio(2 * hit, named + real)
        return {"f1": f1, "precision": _ratio(hit, named), "recall": _ratio(hit, real)}

    cuts = {0.5, *(i / 100 for i in range(5, 96)), *(float(p) for p in probs if 0 < p < 1)}
    scored = {c: score(c) for c in cuts}
    cut = max(scored, key=lambda c: (scored[c]["f1"], -abs(c - 0.5)))
    plain = {f"default_{k}": v for k, v in scored[0.5].items()}
    return {"threshold": round(cut, 4), **scored[cut], "default_threshold": 0.5, **plain}


def _question_metrics(q: Mapping[str, Any], probs: Any, y: Any, nll: float) -> dict[str, Any]:
    import numpy as np

    n = len(y)
    if not np.isfinite(probs).all():
        return {"type": q["type"], "examples": n, "nll": nll}
    if q["type"] == "noul":
        p = probs[:, 0]
        yes = y >= 0.5
        truth = np.where(yes, 0, 1)
        pred = np.where(p >= 0.5, 0, 1)
        said = p
        seen = y
        sure = np.maximum(p, 1 - p)
        extra: dict[str, Any] = {
            "brier": float(((p - y) ** 2).mean()),
            "auroc": stats.auroc(p.tolist(), yes.tolist()),
            "default_threshold": 0.5,
            "recommended_threshold": _best_threshold(p, yes),
        }
    else:
        truth = y.astype(int)
        pred = probs.argmax(axis=1)
        said = sure = probs.max(axis=1)
        seen = (pred == truth).astype(float)
        extra = {"brier": float(((probs - np.eye(probs.shape[1])[truth]) ** 2).sum(axis=1).mean())}
    if q["type"] == "score":
        grid = np.arange(probs.shape[1])
        expected = probs @ grid
        near = np.rint(expected).astype(int)
        counts = [np.bincount(v, minlength=len(grid)) for v in (truth, near)]
        chance = counts[0] @ ((grid[:, None] - grid[None]) ** 2) @ counts[1] / n
        extra["mae"] = float(np.abs(expected - truth).mean())
        extra["qwk"] = 1 - float(((truth - near) ** 2).sum()) / float(chance) if chance else None
    bins = [
        {
            "lo": i / 10,
            "hi": (i + 1) / 10,
            "count": int(c),
            "mean_predicted": _ratio(ps, c),
            "mean_observed": _ratio(os_, c),
        }
        for i, (ps, os_, c) in enumerate(stats.calibration_bin_sums(said.tolist(), seen.tolist()))
        if c
    ]
    per: dict[str, dict[str, Any]] = {}
    for i, option in enumerate(q["options"]):
        hit = int(((truth == i) & (pred == i)).sum())
        named = int((pred == i).sum())
        support = int((truth == i).sum())
        per[option] = {
            "precision": _ratio(hit, named),
            "recall": _ratio(hit, support),
            "f1": _ratio(2 * hit, named + support),
            "support": support,
        }
    f1s = [row["f1"] for row in per.values() if row["support"]]
    return {
        "type": q["type"],
        "examples": n,
        "nll": nll,
        "ece": stats.expected_calibration_error(
            sure.tolist(), (pred == truth).astype(float).tolist()
        ),
        "calibration_bins": bins,
        "accuracy": float((truth == pred).mean()),
        "macro_f1": sum(f1s) / max(1, len(f1s)),
        "per_option": per,
        **extra,
    }


def _judge_question(
    q: Mapping[str, Any], fit: Mapping[str, Any], zero_shot: Any, y: Any, folds: Any
) -> tuple[dict[str, Any], dict[int, tuple[float, float]], dict[str, Any] | None]:
    """The question's report, its held-out ``{row: (NLL before, after)}``, and its yes/no cut."""
    kind = q["type"]
    keys = ("lr", "init", "best_epoch", "select_loss", "temperature", "sweep")
    report: dict[str, Any] = {
        "type": kind,
        "options": q["options"],
        "training": {k: fit[k] for k in keys},
    }
    tuned = fit["logits"] / fit["temperature"]
    select = folds["select"]
    cut = None
    if select:
        zero = _ordinal_loss(kind, zero_shot[select], y[select])
        report["training"]["zero_shot_select_loss"] = float(zero)
        if kind == "noul":
            probs = _probabilities(kind, tuned[select])[:, 0]
            cut = _best_threshold(probs, y[select].cpu().numpy() >= 0.5)
    held = folds["report"]
    nlls = []
    for label, logits in (("before", zero_shot.double()), ("after", tuned)) if held else ():
        nlls.append(_nll(kind, logits[held], y[held]).tolist())
        probs = _probabilities(kind, logits[held])
        truth = y[held].double().cpu().numpy()
        report[label] = _question_metrics(q, probs, truth, pol.mean(nlls[-1]))
    if held and cut:
        report["after"].update(recommended_threshold=cut, select_recommended_threshold=cut)
    return report, dict(zip(held, zip(*nlls, strict=True), strict=True)) if held else {}, cut


def run_decision_recipe(
    recipe: Any,
    *,
    rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
    eval_mode: str = "fast",
    **_: Any,
) -> Any:
    """Train, calibrate, evaluate, and package a ``decision_bundle``."""
    import torch

    if not rows:
        raise ActuatorRefusal("Decision recipe received 0 training rows.")
    run = pol.Run(recipe, output_dir, eval_mode)
    cfg = run.cfg
    questions = resolve_decision_questions(rows, cfg["questions"])
    asked_cuts = cfg["thresholds"] or {}
    wrong = [n for n in asked_cuts if questions.get(n, {}).get("type") != "noul"]
    if wrong:
        raise ActuatorRefusal(f"transform.decision.thresholds: {wrong} are no yes-or-no questions.")
    run.split(names_of(r, pol.prompt_key(r.get("state"))) for r in rows)
    seen = {}
    with run.backbone() as (model, tok):
        cfg["label_tokens"] = {
            n: _single_token_labels(tok, len(q["options"])) for n, q in questions.items()
        }
        longest = cfg["max_length"]
        for name, q in questions.items():
            raw_ans = {i: (r.get("expected_output") or {}).get(name) for i, r in enumerate(rows)}
            answers = {i: _encode_target(name, q, a) for i, a in raw_ans.items() if a is not None}
            if not answers:
                raise ActuatorRefusal(f"Decision question {name!r} has 0 labeled rows.")
            prompts = (
                _decision_ids(tok, rows[i].get("state"), name, q, cfg, longest) for i in answers
            )
            ids = cfg["label_tokens"][name]["token_ids"]
            read = [(h, _zero_shot(q, z, ids)) for h, z in pol.read_states(model, prompts)]
            x, base = (torch.stack(part) for part in zip(*read, strict=True))
            if not base.isfinite().all():
                how = f"{model.device.type} / {str(model.dtype).removeprefix('torch.')}"
                raise ActuatorRefusal(f"The original model scored non-finite values ({how}).")
            y = torch.tensor(list(answers.values()), device=base.device)
            seen[name] = (list(answers), x.to(base.device), base, y)

    dealt = run.folds
    tensors: dict[str, Any] = {}
    heads: dict[str, Any] = {}
    reports: dict[str, Any] = {}
    fits = []
    paired: dict[int, list[tuple[float, float]]] = {}
    for name, (which, x, base, y) in seen.items():
        q = questions[name]
        at = {row: i for i, row in enumerate(which)}
        run.folds = {k: [at[r] for r in v if r in at] for k, v in dealt.items()}
        if not run.folds["train"]:
            raise ActuatorRefusal(f"Decision question {name!r} has 0 training rows.")
        kind = q["type"]
        fit = run.train_head(
            x,
            lambda z, i, kind=kind, y=y: _ordinal_loss(kind, z, y[i]),
            outputs=base.shape[1],
            lrs=cfg["lrs"],
            inits=cfg["inits"] if run.folds["select"] else ("residual",),
            base=base,
            calibrate=lambda z, i, kind=kind, y=y: _nll(kind, z, y[i]).mean(),
        )
        fits.append(fit)
        reports[name], held, cut = _judge_question(q, fit, base, y, run.folds)
        for i, pair in held.items():
            paired.setdefault(which[i], []).append(pair)
        tensors |= {f"{name}.{k}": v for k, v in fit["tensors"].items()}
        heads[name] = {
            **{k: fit[k] for k in ("lr", "init", "best_epoch", "temperature")},
            **({"recommended_threshold": cut["threshold"]} if cut else {}),
            **({"threshold": asked_cuts[name]} if name in asked_cuts else {}),
        }
    run.folds = dealt
    means = [
        [pol.mean(side) for side in zip(*pairs, strict=True)] for _, pairs in sorted(paired.items())
    ]
    before, after = zip(*means, strict=True) if means else ((), ())
    return run.finish(
        tensors,
        facts={"fingerprint": _questions_fingerprint(questions)},
        config={
            "questions": questions,
            "heads": heads,
            "label_tokens": cfg["label_tokens"],
            "head": {"kind": "residual_mlp", "hidden": cfg["hidden_dim"]},
            "prompt_format": PROMPT_FORMAT,
            "read_twice_max_tokens": cfg["read_twice_max_tokens"],
            "max_seq_len": cfg["max_length"],
            "calibrated": any(fit["calibrated"] for fit in fits),
        },
        report={
            "questions": reports,
            "paired_report_items": len(means),
            "before_mean_nll": pol.mean(before, default=None),
            "after_mean_nll": pol.mean(after, default=None),
        },
        steps=sum(fit["steps"] for fit in fits),
        train_loss=pol.mean(fit["train_loss"] for fit in fits),
        heldout=("nll", before, after),
    )


# Using a bundle


@dataclass(frozen=True)
class YesNoAnswer:
    value: bool
    probability: float


@dataclass(frozen=True)
class ChoiceAnswer:
    value: str
    confidence: float
    probabilities: dict[str, float]


@dataclass(frozen=True)
class ScoreAnswer:
    value: Any
    expected: float
    confidence: float
    probabilities: dict[str, float]


class Answers(dict):
    """The answers by question name, also readable as attributes."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"no answer for {name!r}") from None


@dataclass(frozen=True)
class DecisionResult:
    data: Any
    values: dict[str, Any]
    answers: Answers
    bundle_manifest_sha256: str = ""
    fallback: bool = False
    fallback_reason: str | None = None

    def __getattr__(self, name: str) -> Any:
        try:
            return self.__dict__["values"][name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def value(self) -> Any:
        if len(self.values) != 1:
            raise AttributeError(f"value needs 1 answer; got {len(self.values)}.")
        return next(iter(self.values.values()))


def questions_of_schema(schema: Any) -> dict[str, dict[str, Any]]:
    """The questions a caller's schema asks: Actuator questions, a JSON Schema, a Pydantic model,
    or a dataclass."""
    if schema is None:
        return {}
    if (
        isinstance(schema, type)
        or dataclasses.is_dataclass(schema)
        or hasattr(schema, "model_dump")
    ):
        from pydantic import TypeAdapter

        schema = TypeAdapter(schema if isinstance(schema, type) else type(schema)).json_schema()
    if not isinstance(schema, Mapping):
        why = f"a decision schema is a mapping, a Pydantic model or a dataclass, not {schema!r}."
        raise ContractMismatch(why, errors=(why,))
    props = schema.get("properties")
    if isinstance(props, Mapping):
        shared = schema.get("$defs") or {}
        resolved: dict[str, Any] = {}
        for name, prop in props.items():
            p = shared.get(str(prop.get("$ref")).rpartition("/")[2], prop)
            values: Any = (True, False) if p.get("type") == "boolean" else p.get("enum") or ()
            if (
                not values
                and p.get("type") == "integer"
                and None not in (p.get("minimum"), p.get("maximum"))
            ):
                values = range(int(p["minimum"]), int(p["maximum"]) + 1)
            q = _question_of_values(list(values), name) if values else None
            if q is None:
                raise ContractMismatch(
                    f"JSON Schema field {name!r} cannot map to a decision question."
                )
            resolved[name] = q
        schema = resolved
    try:
        return {str(n): normalize_question(n, spec) for n, spec in schema.items()}
    except (ActuatorRefusal, AttributeError) as exc:
        raise ContractMismatch(str(exc), errors=(str(exc),)) from None


def _compare_questions(
    asked: Mapping[str, Mapping[str, Any]], trained: Mapping[str, Mapping[str, Any]]
) -> tuple[list[str], list[str]]:
    """``(errors, warnings)`` of a caller's questions against the trained ones."""
    errs: list[str] = []
    warns = [f"{t}: trained in bundle, omitted by caller schema" for t in trained if t not in asked]
    for name, q in asked.items():
        have = trained.get(name)
        if have is None:
            errs.append(f"{name}: not trained in bundle")
            continue
        want = q["options"]
        got = have["options"]
        if have["type"] != q["type"]:
            errs.append(f"{name}: bundle is {have['type']!r}, schema expects {q['type']!r}")
        elif q["type"] == "choice":
            errs += [f"{name}: option {o!r} not in bundle" for o in want if o not in got]
            errs += [f"{name}: bundle option {o!r} forbidden" for o in got if o not in want]
            if sorted(want) == sorted(got) and want != got:
                warns.append(f"{name}: options order differs")
        elif q["type"] == "score":
            ours = q.get("levels") or want
            theirs = have.get("levels") or got
            if list(map(_level, ours)) != list(map(_level, theirs)):
                errs.append(f"{name}: score levels {theirs} != {ours}")
    return errs, warns


def _answer(q: Mapping[str, Any], levels: Any, logits: Any, threshold: float) -> Any:
    """One head's calibrated logits as a typed answer."""
    if q["type"] == "noul":
        p = float(logits.sigmoid()[0])
        return YesNoAnswer(p >= threshold, p)
    probs = logits.softmax(-1).tolist()
    entropy = -sum(p * math.log(p) for p in probs if p > 0)
    confidence = min(1.0, max(0.0, 1.0 - entropy / math.log(len(probs))))
    names = list(levels or q["options"]) if q["type"] == "score" else q["options"]
    best = names[probs.index(max(probs))]
    spread = {str(n): p for n, p in zip(names, probs, strict=True)}
    if q["type"] == "choice":
        return ChoiceAnswer(str(best), confidence, spread)
    numbers = list(map(_level, names))
    grid = range(len(names)) if any(isinstance(v, str) for v in numbers) else numbers
    expected = sum(float(v) * p for v, p in zip(grid, probs, strict=True))
    return ScoreAnswer(best, expected, confidence, spread)


class DecisionHandle(pol.Bundle):
    """A trained ``decision`` bundle: ask its questions about any input."""

    kind = "decision"

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        schema: Any = None,
        thresholds: Mapping[str, float] | None = None,
        device: str = "auto",
        feature_extractor: Any = None,
    ) -> None:
        super().__init__(bundle_dir, device=device)
        self.questions: dict[str, dict[str, Any]] = self.config.get("questions") or {}
        heads = self.config.get("heads") or {}
        if not self.questions or self.questions.keys() - heads.keys():
            raise IntegrityError("decision_config.json missing questions/heads metadata.")
        errs = []
        if _questions_fingerprint(self.questions) != self.config.get("fingerprint"):
            errs.append("fingerprint mismatch")
        for name, q in self.questions.items():
            outputs = 1 if q["type"] == "noul" else len(q["options"])
            weight = self.tensors.get(f"{name}.fc2.weight")
            if weight is None or len(weight) != outputs:
                errs.append(f"{name}: head does not have {outputs} output(s)")
        self.schema = schema
        self._asked = questions_of_schema(schema)
        errs += _compare_questions(self._asked, self.questions)[0]
        self.require_contract(errs, "Decision")
        self._cuts = dict(thresholds or {})
        for name, cut in self._cuts.items():
            noul = self.questions.get(name, {}).get("type") == "noul"
            if not noul or not pol.is_number(cut) or not 0 <= cut <= 1:
                raise ValueError(f"Invalid threshold for {name!r}: {cut!r}.")
        self._feature_extractor = feature_extractor
        self._heads: dict[str, Any] = {}

    def check(self, schema: Any = None) -> dict[str, Any]:
        """Compare a caller schema (default: the one opened with) with the trained questions."""
        target = self.schema if schema is None else schema
        errs, warns = (
            ([], [])
            if target is None
            else _compare_questions(questions_of_schema(target), self.questions)
        )
        return {
            "ok": not errs,
            "errors": errs,
            "warnings": warns,
            "questions": list(self.questions),
        }

    def _ask(self, state: Any, name: str) -> Any:
        import torch

        q = self.questions[name]
        head = self._heads.setdefault(name, pol.open_head(self.tensors, f"{name}."))
        if self._feature_extractor is not None:
            h_raw, base_raw = self._feature_extractor(state, name, q)
            h = torch.as_tensor(h_raw, dtype=torch.float32)
            base = torch.as_tensor(base_raw, dtype=torch.float32)
        else:
            model, tok = self.backbone()
            ids = _decision_ids(tok, state, name, q, self.config, int(self.config["max_seq_len"]))
            h, z = next(pol.read_states(model, [ids]))
            base = _zero_shot(q, z, self.config["label_tokens"][name]["token_ids"]).cpu()
        with torch.no_grad():
            logits = pol.finite(head(h, base), f"The head for {name!r}").double()
        logits = logits / self.config["heads"][name]["temperature"]
        levels = self._asked.get(name, {}).get("levels") or q.get("levels")
        cut = self._cuts.get(name, self.config["heads"][name].get("threshold", 0.5))
        return _answer(q, levels, logits, cut)

    def _shape(self, values: dict[str, Any]) -> Any:
        """The values as the caller's own Pydantic model or dataclass, when one was given."""
        if hasattr(self.schema, "model_construct"):
            return self.schema.model_construct(**values)
        if isinstance(self.schema, type) and dataclasses.is_dataclass(self.schema):
            fields = {f.name for f in dataclasses.fields(self.schema)}
            return self.schema(**values) if fields == values.keys() else dict(values)
        return dict(values)

    def decide(
        self, x: Any, *, only: Sequence[str] | None = None, default: Any = None
    ) -> DecisionResult:
        """Answer every question (or ``only`` some) about ``x``: text, chat turns, or an object.

        ``default`` is returned, marked ``fallback``, if the model itself fails."""
        if not (isinstance(x, (str, list, tuple, Mapping)) or hasattr(x, "__dict__")):
            raise TypeError(f"Unsupported decide() input {type(x).__name__}.")
        state = x if isinstance(x, (str, list, tuple)) else _as_mapping(x)
        valid = list(self._asked or self.questions)
        names = valid if only is None else [only] if isinstance(only, str) else list(only)
        if not names or len(set(names)) != len(names):
            raise ValueError(f"only= must name distinct non-empty questions; got {names}.")
        unknown = [n for n in names if n not in valid]
        if unknown:
            self.require_contract([f"unknown question {n!r}" for n in unknown], "Decision")
        sha = self.manifest_sha256
        try:
            answers = Answers({name: self._ask(state, name) for name in names})
            values = {name: a.value for name, a in answers.items()}
            return DecisionResult(self._shape(values), values, answers, sha)
        except (ActuatorRefusal, ValueError, TypeError):
            raise
        except Exception as exc:
            if default is None:
                raise
            log.warning("decision bundle %s failed (%s); returning default", self.bundle_dir, exc)
            given = _as_mapping(default)
            values = {n: given.get(n) for n in names}
            return DecisionResult(default, values, Answers(), sha, True, str(exc))

    def decide_many(
        self, xs: Iterable[Any], *, only: Sequence[str] | None = None, default: Any = None
    ) -> list[DecisionResult]:
        return [self.decide(x, only=only, default=default) for x in xs]


open_decision = DecisionHandle
__all__ = ["ContractMismatch", "IntegrityError", "open_decision", "open_router"]
