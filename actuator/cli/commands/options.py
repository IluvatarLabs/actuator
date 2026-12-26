"""Translate ``train`` and ``run`` CLI flags into dotted recipe settings."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any, NamedTuple

from actuator.cli.flags import DEFAULT_EVAL_MODE, EVAL_MODES
from actuator.errors import ActuatorRefusal
from actuator.eval.judge_llm import text_or_file
from actuator.eval.spec import EPISTEMIC, HELDOUT, SAFETY, lm_eval_task, normalize_canary_suites
from actuator.recipes.schema import flags
from actuator.recipes.schema.places import leaves

_SETTING = re.compile(r"`([a-z]\w*(?:\.\w+)*)(?:: ?([^`]*))?`")
_AUDITS = {SAFETY: "eval.safety_audit", EPISTEMIC: "eval.epistemic"}
_BESIDE_SUITE = {SAFETY: "eval.safety_audit", "science": "eval.epistemic"}
_ANCHOR = "control.preserve.safety_anchor"
_PATIENCE = "training.early_stopping_patience"
_OWN = {
    "model": "--model",
    "transform.kind": "--goal",
    "transform.dataset": "--data",
    "eval.mode": "--eval",
    "eval.checks": "--eval",
    "control.preserve.replay_dataset": "--replay-mix",
}


class Asked(NamedTuple):
    settings: dict[str, Any]
    typed: dict[str, str]

    def ask(self, flag: str, settings: Mapping[str, Any]) -> None:
        for path, value in settings.items():
            if self.settings.setdefault(path, value) != value:
                raise ActuatorRefusal(
                    f"{self.typed[path]} and {flag} set `{path}` differently: pass one of them. "
                    "Nothing was written."
                )
            self.typed.setdefault(path, flag)

    def words(self, text: str) -> str:
        def replace(found: re.Match[str]) -> str:
            path, value = found.groups()
            if path in self.typed and value in (None, str(self.settings[path]).lower()):
                return self.typed[path]
            if path in _OWN:
                return f"{_OWN[path]} {value or ''}".rstrip()
            if path not in flags.flagged():
                return found[0]
            if value in (None, "true", "false", "null"):
                return flags.shown(path, {"false": False, "null": None}.get(value, True))
            return f"{flags.shown(path)} {value}"

        text = text.replace("remove `lora`", "add --full-finetuning").replace(
            "set `lora.r: 16`", "leave out --full-finetuning"
        )
        text = _SETTING.sub(replace, text)
        return re.sub(r"\b(R|r)emove --", lambda m: "Ll"[m[1] == "r"] + "eave out --", text)


def _evaluation(told: str, command: str) -> dict[str, Any]:
    audits = {part.strip().lower() for part in told.split(",")}
    if audits <= {*_AUDITS}:
        return {"eval.mode": DEFAULT_EVAL_MODE, **{_AUDITS[n]: True for n in audits}}
    if told.startswith("judge:"):
        return {"eval.mode": DEFAULT_EVAL_MODE, "eval.judge": flags.value_of("eval.judge", told)}
    if told in (HELDOUT, *EVAL_MODES):
        return {"eval.mode": told if told in EVAL_MODES else DEFAULT_EVAL_MODE}
    if command == "run":
        raise ValueError("is no check of `actuator run`; name it in the recipe's `eval.checks`")
    return {
        "eval.mode": DEFAULT_EVAL_MODE if lm_eval_task(told) is None else "strict",
        "eval.checks": [told],
    }


def _replayed(told: str) -> dict[str, Any]:
    path, _, share = told.strip().rpartition(":")
    try:
        ratio = flags.value_of("control.preserve.replay_ratio", share)
    except ValueError:
        path = ""
    if not path.strip():
        raise ValueError(
            "must be PATH:RATIO, a dataset file or Hub id and a RATIO below 1 (e.g. general.jsonl:0.1)"
        )
    return {"control.preserve.replay_dataset": path.strip(), "control.preserve.replay_ratio": ratio}


def _own_flags(args: Any, patience: int) -> Iterator[tuple[str, dict[str, Any]]]:
    told = str(args.eval or "").strip()
    chosen = args.no_eval or args.verify_export or args.command == "train"
    if args.no_eval:
        yield "--no-eval", {"eval.mode": "none"}
    if args.verify_export:
        yield "--verify-export", {"eval.mode": "strict"}
    if told and not (chosen and told in (DEFAULT_EVAL_MODE, HELDOUT)):
        yield f"--eval {told}", _evaluation(told, args.command)
    if args.replay_mix:
        yield f"--replay-mix {args.replay_mix}", _replayed(args.replay_mix)
    if args.early_stop:
        yield "--early-stop", {"training.select_best": True, _PATIENCE: patience}
    if getattr(args, "full_finetuning", False):
        yield "--full-finetuning", {"lora": None}


def settings_of(args: Any, recipe: Any = None) -> Asked:
    asked = Asked({}, {})
    for path, value in flags.typed(args).items():
        said = text_or_file(value, "--criteria") if path == "eval.criteria" and value else value
        asked.ask(flags.shown(path, value), {path: said})
    usual = recipe and recipe.trainer_settings.early_stopping_patience
    try:
        for flag, settings in _own_flags(args, asked.settings.get(_PATIENCE, usual or 3)):
            asked.ask(flag, settings)
    except ValueError as exc:
        raise ActuatorRefusal(f"{exc}. Nothing was written.") from None
    control = getattr(args, "control", None)
    if control:
        asked.ask("control", dict(leaves({"control": control})))
    if asked.settings.get(_ANCHOR):
        asked.ask(asked.typed[_ANCHOR], {"eval.safety_audit": True})
    for suite in normalize_canary_suites(asked.settings.get("eval.canary")):
        audit = _BESIDE_SUITE.get(suite)
        if audit:
            asked.ask(asked.typed["eval.canary"], {audit: True})
    for path, flag in asked.typed.items():
        above = path.rpartition(".")[0]
        if above in asked.typed and asked.settings[above] is None:
            raise ActuatorRefusal(
                f"{asked.typed[above]} leaves out `{above}`, and {flag} sets it up: "
                "pass one of them. Nothing was written."
            )
    return asked
