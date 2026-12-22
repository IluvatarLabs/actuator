# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Job kinds, CLI parser introspection, option-to-argv translation, and file tail helpers."""

from __future__ import annotations

import argparse
import functools
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.data.rows import SUFFIXES
from actuator.errors import ActuatorRefusal
from actuator.recipes import named

COMMANDS: dict[str, list[str]] = {
    "recipe": ["run"],
    "pipeline": ["run"],
    "search": ["search"],
    "train": ["train", "--data"],
    "generate": ["data", "generate"],
    "export": ["export"],
    "resume": ["resume"],
    "push": ["push"],
    "eval": ["eval"],
    "merge": ["merge"],
    "abliterate": ["abliterate"],
    "convert": ["convert"],
    "steer": ["steer"],
    "diff": ["diff"],
    "compress-rotate": ["compress", "rotate"],
    "compress-prune": ["compress", "prune"],
    "compress-recover": ["compress", "recover"],
    "data-validate": ["data", "validate"],
    "data-split": ["data", "split"],
    "data-filter": ["data", "filter"],
    "corpus-build": ["data", "build"],
    "corpus-pull": ["data", "pull"],
}

REPORT_FLAGS: dict[str, str | None] = {kind: "--out" for kind in COMMANDS} | {
    "push": None,
    "data-validate": None,
}
FILTERED = "kept.jsonl"
SOURCE_KEYS: dict[str, str] = {
    "pipeline": "recipe",
    "export": "artifact",
    "push": "artifact",
    "eval": "artifact",
    "diff": "artifact",
    "abliterate": "model",
    "convert": "model",
    "steer": "model",
    "compress-rotate": "model",
    "compress-prune": "model",
    "compress-recover": "model",
}
FOLDER_SOURCES = (
    "export",
    "push",
    "eval",
    "diff",
    "compress-rotate",
    "compress-prune",
    "compress-recover",
)
ROWS_KINDS = ("train", "data-validate", "data-split", "data-filter")
FORMATS = ("gguf", "merged", "torchao", "vllm", "mlx", "adapter", "lora-gguf")
BY_JOB = ("export", "push", "eval", "diff")
RUNS = (
    "train",
    "recipe",
    "pipeline",
    "resume",
    "search",
    "merge",
    "abliterate",
    "convert",
    "steer",
    "compress-rotate",
    "compress-prune",
    "compress-recover",
)
NUMBERED = tuple(
    kind
    for kind in COMMANDS
    if kind
    not in (
        "export",
        "push",
        "diff",
        "generate",
        "data-validate",
        "data-split",
        "data-filter",
        "corpus-build",
        "corpus-pull",
    )
)
PROJECT_LIMIT = 80
SERVER_FLAGS = frozenset(
    {"--out", "--report", "--dry-run", "--json", "--overwrite", "--live", "--new-run-id"}
)
OWNED: dict[str, frozenset[str]] = {
    "train": frozenset({"--data"}),
    "pipeline": frozenset(
        {
            "--eval",
            "--no-eval",
            "--verify-export",
            "--strict-gate",
            "--export",
            "--canary",
            "--safety-canary",
            "--preserve-safety",
            "--safety-data",
            "--judge",
            "--preserve-kl",
            "--replay-mix",
            "--adaptive-kl",
            "--adaptive-kl-ema",
            "--adaptive-kl-factor",
            "--agem",
            "--early-stop",
            "--no-cache",
            "--fsdp-offload",
            "--gpus",
        }
    ),
}
RESERVED = frozenset(
    {
        "kind",
        "project",
        "again_from",
        "source_path",
        "source_text",
        "source_name",
        "source_hub",
        "artifact",
        "job",
        "out",
    }
)
RESERVED_BY_KIND: dict[str, frozenset[str]] = {
    "train": frozenset({"mode", "overrides", "more_sources"}),
    "export": frozenset({"format"}),
    "corpus-build": frozenset({"spec_yaml", "name"}),
    "corpus-pull": frozenset(
        {"source", "source_path", "provider_project", "name", "tag", "feedback", "since", "until"}
    ),
}
SPEC_FIELDS = ("backend", "model", "endpoint", "max_new_tokens")
TRAIN_SUFFIXES = tuple(s for s in SUFFIXES if s != ".parquet")
SUMMARY_KEYS = (
    "id",
    "kind",
    "status",
    "exit_code",
    "cancelled",
    "report",
    "source",
    "command",
    "created_at",
    "started_at",
    "finished_at",
    "request",
    "run_number",
)
LATER_KEYS: dict[str, Any] = {"request": None, "run_number": None}
OPTIONAL_KEYS: dict[str, Any] = {
    "lost": False,
    "stop_requested": False,
    "project": None,
    "again_from": None,
}
KEEPS = ("train", "recipe", "resume")

_METHOD_WORDS = {
    "sft": "learning from examples",
    "dpo": "learning from preference pairs",
    "orpo": "learning from preference pairs, in one step",
    "simpo": "learning from preference pairs without a reference model",
    "kto": "learning from answers marked good or bad",
    "grpo": "learning by trying, with a score",
    "distill": "learning from a teacher model",
    "self_distill": "learning from hints in your examples",
    "reward": "learning to score answers (a reward model)",
    "circuit_breaker": "hardening safety guardrails (circuit breaker)",
}

CHOICE_WORDS: dict[str, dict[str, str]] = {
    "recipe": {
        "balanced": "balanced (the default length)",
        "best": "thorough",
        "fast": "quick try",
        "low-memory": "low memory",
    },
    "method": _METHOD_WORDS,
    "export": {"adapter": "the adapter alone", "merged": "one whole model, the adapter merged in"},
    "quant": {
        "nf4": "4-bit, for NVIDIA graphics cards",
        "affine4": "4-bit, for Macs with Apple silicon",
    },
    "q_bits": {str(b): f"{b} bits per weight" for b in (2, 3, 4, 5, 6, 8)},
    "device": {
        "cpu": "the processor",
        "mps": "the Mac's graphics",
        "cuda": "an NVIDIA graphics card",
    },
    "dtype": {
        "float32": "32-bit (float32)",
        "float16": "16-bit (float16)",
        "bfloat16": "16-bit (bfloat16)",
        "fp32": "32-bit (fp32)",
        "fp16": "16-bit (fp16)",
        "bf16": "16-bit (bf16)",
    },
    "vllm_mode": {
        "colocate": "sharing the training graphics card",
        "server": "on another graphics card",
        "async": "on another graphics card, while training goes on",
        "sequential": "taking turns on this graphics card",
    },
    "vllm_weight_sharing": {
        "none": "Off",
        "auto": "Automatic",
        "shared": "Zero-copy shared",
        "sleep": "Sleep between steps",
    },
    "actgra_remainder_bits": {"4": "4-bit compact", "8": "8-bit high precision"},
    "teacher_model_kind": {
        "base": "the starting model",
        "ema": "a slow-moving copy of the model",
        "live": "the model as it trains",
    },
    "rubric_mode": {"veto": "can only take points away", "score": "adds to the score"},
    "reward_normalization": {
        "group": "within each group of answers",
        "batch": "across the whole batch",
        "none": "as scored, not rescaled",
        "per_reward": "each reward balanced on its own",
    },
    "moe_router": {"freeze": "keep fixed", "train": "let it train"},
    "lora_merge_aware": {"bf16": "match the merged 16-bit model"},
}
_EXAMPLE_KEYS = ("data", "eval_data", "calibration_data")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def project_name(raw: Any, *, what: str = "project") -> str | None:
    """Normalize a project name: collapse whitespace, strip, bound to PROJECT_LIMIT."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ActuatorRefusal(f"{what} must be a string, not {type(raw).__name__}")
    cleaned = re.sub(r"\s+", " ", raw).strip()
    if not cleaned:
        return None
    if len(cleaned) > PROJECT_LIMIT:
        raise ActuatorRefusal(
            f"{what} is {len(cleaned)} characters long; the maximum is {PROJECT_LIMIT}"
        )
    return cleaned


def train_suffix(name: str | None) -> str:
    suffix = Path(name or "source.jsonl").suffix.lower()
    if suffix not in TRAIN_SUFFIXES:
        raise ActuatorRefusal(f"source_name {name!r} does not end in one of {list(TRAIN_SUFFIXES)}")
    return suffix


class RootInUse(ActuatorRefusal):
    """Another ``actuator serve`` holds this jobs root."""


class NotFinished(ActuatorRefusal):
    """A job is queued or running, so removal is refused (HTTP 409)."""


def columns_flag(columns: Any) -> str:
    if not isinstance(columns, dict) or not all(
        isinstance(key, str) and isinstance(value, str) and key and value
        for key, value in columns.items()
    ):
        raise ActuatorRefusal(
            (
                "columns maps a column of your file to the field it fills, for example "
                '{"question": "prompt", "answer": "completion"}'
            )
        )
    for name in (*columns, *columns.values()):
        if "," in name or "=" in name:
            raise ActuatorRefusal(
                f"the column {name!r} has a comma or an equals sign in its name, which the "
                "column mapping cannot pass on; rename that column in your file"
            )
    return "--columns=" + ",".join(f"{key}={value}" for key, value in columns.items())


def _train_options(body: dict[str, Any]) -> list[str]:
    opts: list[str] = []
    more = body.get("more_sources")
    weights = body.get("mix_weights")
    if more is not None:
        if not isinstance(more, list) or not all(isinstance(m, str) and m for m in more):
            raise ActuatorRefusal(
                (
                    "more_sources lists further datasets to mix in, each a file on this "
                    'computer or a Hub dataset id, for example ["more.jsonl", '
                    '"owner/name"]'
                )
            )
        for source in more:
            opts += ["--data", source]
    if isinstance(weights, list):
        if not all(isinstance(w, (int, float)) and not isinstance(w, bool) for w in weights):
            raise ActuatorRefusal(
                "mix_weights lists one number per dataset, in order, for example [0.7, 0.3]"
            )
        opts.append("--mix-weights=" + ",".join(str(w) for w in weights))
    return opts


class _Refused(Exception):
    """A parser error raised instead of argparse exiting."""


def _refuse(message: str) -> None:
    raise _Refused(message)


@functools.cache
def _parser() -> argparse.ArgumentParser:
    from actuator.cli._main import build_parser

    parser = build_parser()
    stack = [parser]
    while stack:
        each = stack.pop()
        setattr(each, "error", _refuse)
        for action in each._actions:
            if isinstance(action, argparse._SubParsersAction):
                stack.extend(action.choices.values())
    return parser


def _command_parser(kind: str) -> argparse.ArgumentParser:
    parser = _parser()
    for word in (w for w in COMMANDS[kind] if not w.startswith("-")):
        found = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
        parser = found.choices[word]
    return parser


def parse_argv(argv: list[str]) -> argparse.Namespace:
    """Parse ``argv`` using the CLI parser, raising ``ActuatorRefusal`` on invalid args."""
    try:
        return _parser().parse_args(argv)
    except _Refused as exc:
        raise ActuatorRefusal(f"The command line does not take this request: {exc}") from None


def _kind_of(action: argparse.Action) -> tuple[str, list[Any] | None]:
    if action.nargs == 0:
        return "switch", None
    if action.dest in named.KEYS:
        schema = named.KEYS[action.dest].json_schema()
        branches = [b for b in schema.get("anyOf", [schema]) if b.get("type") != "null"]
        if branches and all("enum" in b or "const" in b for b in branches):
            return "choice", [v for b in branches for v in b.get("enum", [b.get("const")])]
        types = {branch.get("type") for branch in branches}
        return ("number" if types and types <= {"integer", "number"} else "text"), None
    if action.choices:
        return "choice", list(action.choices)
    if action.type in (int, float):
        return "number", None
    return "text", None


def _plain_default(value: Any) -> Any:
    if value is argparse.SUPPRESS:
        return None
    if isinstance(value, tuple):
        value = list(value)
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return str(value)
    return value


def _choice_words(kind: str, name: str) -> dict[str, str] | None:
    if kind == "train" and name in ("goal", "method"):
        from actuator.recipes.train import GOAL_WORDS

        return dict(GOAL_WORDS)
    if name == "method" and kind.startswith("compress-"):
        return None
    return CHOICE_WORDS.get(name)


def _tokens_words(count: int) -> str:
    for size, unit in ((1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if count >= size:
            value = count / size
            figure = f"{value:.0f}" if value >= 10 else f"{value:.1f}".rstrip("0").rstrip(".")
            return f"about {figure} {unit} tokens"
    return f"{count} tokens"


@functools.cache
def _options(kind: str) -> dict[str, tuple[argparse.Action, dict[str, Any]]]:
    parser = _command_parser(kind)
    titles = {id(a): group.title for group in parser._action_groups for a in group._group_actions}
    formatter = parser._get_formatter()
    found: dict[str, tuple[argparse.Action, dict[str, Any]]] = {}
    for action in parser._actions:
        if (
            not action.option_strings
            or action.help is argparse.SUPPRESS
            or isinstance(action, argparse._HelpAction)
        ):
            continue
        longs = [
            o
            for o in action.option_strings
            if o.startswith("--")
            and not (isinstance(action, argparse.BooleanOptionalAction) and o.startswith("--no-"))
        ]
        flag = longs[0] if longs else action.option_strings[0]
        if flag in SERVER_FLAGS or flag in OWNED.get(kind, ()):
            continue
        name = flag.lstrip("-").replace("-", "_")
        kind_of, choices = _kind_of(action)
        found[name] = (
            action,
            {
                "name": name,
                "flag": flag,
                "type": kind_of,
                "choices": choices,
                "default": _plain_default(action.default),
                "help": " ".join(formatter._expand_help(action).split()) if action.help else None,
                "group": titles.get(id(action)),
            },
        )
    if kind == "train" and "goal" in found:
        found.pop("method", None)
    for name, (_action, entry) in found.items():
        said = _choice_words(kind, name)
        if said is None or not entry["choices"]:
            continue
        matched = [c for c in entry["choices"] if str(c) in said]
        if matched:
            entry["choices"] = matched
            entry["choice_words"] = {str(c): said[str(c)] for c in matched}
    if kind == "convert" and "preset" in found:
        from actuator.doors.convert import PRESETS

        found["preset"][1]["choice_words"] = {
            name: _tokens_words(sum(v for k, v in preset.items() if k.endswith("_tokens")))
            for name, preset in PRESETS.items()
        }
    return found


def options(kind: str) -> list[dict[str, Any]]:
    if kind not in COMMANDS:
        raise ActuatorRefusal(f"unknown kind {kind!r}; a job is one of {sorted(COMMANDS)}")
    return [dict(entry) for _, entry in _options(kind).values()]


def _option_argv(
    action: argparse.Action, entry: dict[str, Any], name: str, value: Any
) -> list[str]:
    flag = entry["flag"]
    if action.nargs == 0:
        if not isinstance(value, bool):
            raise ActuatorRefusal(f"{name} is true or false, not {value!r}")
        if isinstance(action, argparse.BooleanOptionalAction):
            return [flag if value else "--no-" + flag[2:]]
        return [flag] if value else []
    if action.nargs == "?" and isinstance(value, bool):
        return [flag] if value else []
    many = isinstance(action, argparse._AppendAction) or action.nargs in ("*", "+")
    if isinstance(value, list) and not many:
        raise ActuatorRefusal(f"{name} takes one value, not a list")
    texts = [
        json.dumps(item)
        if action.dest in named.KEYS or isinstance(item, (bool, dict, list))
        else str(item)
        for item in (value if isinstance(value, list) else [value])
    ]
    return [flag, *texts] if action.nargs in ("*", "+") else [f"{flag}={text}" for text in texts]


def option_argv(kind: str, body: dict[str, Any]) -> list[str]:
    """Translate request options into CLI flags for ``kind``, refusing unknown settings."""
    known = _options(kind)
    aliases = {"method"} if (kind == "train" and "goal" in known) else set()
    own = (
        RESERVED
        | RESERVED_BY_KIND.get(kind, frozenset())
        | {SOURCE_KEYS.get(kind)}
        | (set(SPEC_FIELDS) if kind == "generate" else set())
    )
    unknown = sorted(
        name for name in body if name not in known and name not in aliases and name not in own
    )
    if unknown:
        article = "An" if kind[0] in "aeiou" else "A"
        listed = " or ".join(map(repr, unknown))
        raise ActuatorRefusal(
            f"{article} {kind} job does not take the setting{'s' if len(unknown) > 1 else ''} "
            f"{listed}, so nothing was started. The settings {article.lower()} {kind} job takes "
            f"are listed by GET /v0/jobs/options?kind={kind}.",
            code="setting_unknown",
            facts={"kind": kind, "settings": unknown},
        )
    argv: list[str] = []
    for name, value in body.items():
        if name in own or value is None:
            continue
        if name == "method" and name in aliases:
            if isinstance(value, (bool, dict, list)):
                raise ActuatorRefusal(f"method takes one value, not {value!r}")
            argv.append(f"--method={value}")
            continue
        action, entry = known[name]
        if name == "columns" and isinstance(value, dict):
            argv.append(columns_flag(value))
        elif kind == "train" and name == "mix_weights" and isinstance(value, list):
            continue
        elif kind == "merge" and name == "weights" and isinstance(value, list):
            if not value or not all(
                isinstance(w, (int, float)) and not isinstance(w, bool) for w in value
            ):
                raise ActuatorRefusal(
                    "weights lists one number per adapter, for example [0.6, 0.4]"
                )
            argv += (
                [entry["flag"], *(str(w) for w in value)]
                if action.nargs in ("*", "+")
                else ["--weights=" + ",".join(str(w) for w in value)]
            )
        elif (
            kind == "merge"
            and name == "weights"
            and isinstance(value, str)
            and action.nargs in ("*", "+")
            and "," in value
        ):
            parts = [part.strip() for part in value.split(",") if part.strip()]
            argv += [entry["flag"], *(parts or [value])]
        else:
            argv += _option_argv(action, entry, name, value)
    return argv


def _named_form(body: dict[str, Any]) -> str | None:
    return next(
        (
            form
            for form in FORMATS
            if body.get(form) not in (None, False)
            or body.get(form.replace("-", "_")) not in (None, False)
        ),
        None,
    )


def export_form(body: dict[str, Any]) -> str:
    form = _named_form(body) or body.get("format") or "gguf"
    if form not in FORMATS:
        raise ActuatorRefusal(f"format {form!r} is not one of {list(FORMATS)}")
    return form


def command_words(kind: str, body: dict[str, Any]) -> list[str]:
    words = list(COMMANDS[kind])
    if kind == "export" and _named_form(body) is None:
        words.append(f"--{export_form(body)}")
    return words


def _generation_spec(body: dict[str, Any]) -> str:
    import yaml

    from actuator.data.generate import DOCUMENT_TOKENS
    from actuator.recipes.data import GenerateSpec

    spec = {key: body[key] for key in ("backend", "model", "endpoint") if body.get(key) is not None}
    spec["max_new_tokens"] = body.get("max_new_tokens") or DOCUMENT_TOKENS
    try:
        GenerateSpec(**spec)
    except ValueError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in error['loc'])}: {error['msg']}"
            for error in getattr(exc, "errors", list)()
        ) or " ".join(str(exc).split())
        raise ActuatorRefusal(
            "Writing examples from documents needs backend (ollama or transformers), model and, "
            f"for Ollama, an endpoint on this computer: {problems}"
        ) from None
    return yaml.safe_dump(spec, sort_keys=False)


def resolve_examples(body: dict[str, Any]) -> None:
    from actuator.recipes.train import EXAMPLE, _example

    for key in _EXAMPLE_KEYS:
        value = body.get(key)
        if isinstance(value, str) and value.startswith(EXAMPLE):
            body[key] = _example(value)


def is_frozen_harness_opt(body: dict[str, Any]) -> bool:
    return body.get("harness_opt") in ("gepa", "skillopt") and body.get("coopt") in (None, "off")


def parse_surgery_event(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    is_surgery = obj.get("event") == "surgery.trial" or (
        isinstance(obj.get("trial"), int)
        and not isinstance(obj.get("trial"), bool)
        and "behavior_rate" in obj
    )
    if not is_surgery:
        return None
    payload: dict[str, Any] = {
        "event": "surgery.trial",
        "trial": obj.get("trial"),
        "total_trials": obj.get("total_trials"),
        "behavior_rate": obj.get("behavior_rate"),
        "harmless_kl": obj.get("harmless_kl"),
        "pareto_front": obj.get("pareto_front")
        if isinstance(obj.get("pareto_front"), list)
        else [],
    }
    for extra in ("canary_penalty", "unscored_fraction", "params"):
        if extra in obj:
            payload[extra] = obj[extra]
    return payload


def tail_file(path: Path, offset: int) -> tuple[bytes, int]:
    """Read bytes newly appended to ``path`` after ``offset``."""
    if not path.is_file():
        return b"", offset
    try:
        size = path.stat().st_size
        if size < offset:
            offset = 0
        if size == offset:
            return b"", offset
        with path.open("rb") as handle:
            handle.seek(offset)
            chunk = handle.read(size - offset)
        return chunk, offset + len(chunk)
    except OSError:
        return b"", offset
