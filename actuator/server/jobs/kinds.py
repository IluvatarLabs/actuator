# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Studio's 22 job kinds, and how one request becomes one ``actuator`` command line."""

from __future__ import annotations

import argparse
import enum
import functools
import json
import operator
import re
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

import yaml

from actuator.actuators import quantize
from actuator.cli import artifact
from actuator.cli.declare import flags_of
from actuator.cli.export_flags import ExportFormatFlags
from actuator.cli.flags import OF_ONE_RUN, OVER_A_RECIPE, OVER_ALL_STEPS
from actuator.data.generate import DOCUMENT_TOKENS
from actuator.data.rows import SUFFIXES
from actuator.doors.convert import PRESETS
from actuator.errors import ActuatorRefusal
from actuator.recipes import compat, named
from actuator.recipes.catalog import fetch_catalog
from actuator.recipes.data import GenerateSpec
from actuator.recipes.schema import flags
from actuator.recipes.schema.fields import about
from actuator.recipes.schema.places import words
from actuator.recipes.train import EXAMPLE, GOAL_WORDS, example

EXPORT_FORMATS = tuple(
    n.replace("_", "-") for n in flags_of(ExportFormatFlags) if n != "export_format"
)
WEIGHT_FORMATS = artifact._MODELS
PROJECT_LIMIT = 80
SERVER_FLAGS = frozenset(
    {"--out", "--report", "--dry-run", "--json", "--overwrite", "--live", "--new-run-id"}
)
_PASTED = ("source_path", "source_text")
RESERVED = frozenset(
    {"kind", "project", "again_from", "source_name", "source_hub", "artifact", "job", "out"}
    | {*_PASTED}
)
_PULLED = {
    "tag": "--tag",
    "provider_project": "--project",
    "feedback": "--fb",
    "since": "--from",
    "until": "--to",
}
TRAIN_SUFFIXES = tuple(s for s in SUFFIXES if s != ".parquet")
_CATALOG_PATH = Path(__file__).resolve().parent.parent / "studio_catalog.json"
_CATALOG = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
CHOICE_WORDS: dict[str, dict[str, str]] = {
    **_CATALOG["choice_words"],
    "method": {g.replace("-", "_"): s for g, s in GOAL_WORDS.items()},
    "q_bits": {str(b): f"{b} bits per weight" for b in (2, 3, 4, 5, 6, 8)},
    "dtype": {
        **{n: f"16-bit ({n})" for n in ("float16", "bfloat16", "fp16", "bf16")},
        **{n: f"32-bit ({n})" for n in ("float32", "fp32")},
    },
}


class Is(enum.Flag):
    RUN = enum.auto()
    NUMBERED = enum.auto()
    KEEPS = enum.auto()
    ROWS = enum.auto()
    BY_JOB = enum.auto()
    RECIPE = enum.auto()
    EXAMPLES = enum.auto()
    DATA = enum.auto()
    CORPUS = enum.auto()


@dataclass(frozen=True, kw_only=True)
class JobKind:
    verb: tuple[str, ...] = ()
    traits: Is = Is(0)
    source: str = "file"
    forms: tuple[str, ...] = ()
    engine: str | None = None
    compressor: str | None = None
    done: str | None = None
    project_by: str | None = None
    holds: str = "run"
    out_flag: str | None = "--out"
    out_name: str = ""
    keys: frozenset[str] = frozenset()
    hidden: frozenset[str] = frozenset()
    words: Mapping[str, Mapping[str, str]] = field(default_factory=dict)

    def has(self, trait: Is) -> bool:
        return bool(self.traits & trait)

    @property
    def is_pipeline(self) -> bool:
        return self.has(Is.RECIPE) and self.holds == "pipeline"

    @property
    def is_train(self) -> bool:
        return self.source == "datasets"

    @property
    def is_export(self) -> bool:
        return self.engine == "format"

    @property
    def pauses(self) -> bool:
        return self.holds == "conversion"


_PIPE_HIDDEN = frozenset(
    [f"--{n.replace('_', '-')}" for n in OF_ONE_RUN]
    + [
        one.flag
        for p, one in flags.flagged().items()
        if p.startswith(("eval.", "export.", "control.", *OVER_A_RECIPE))
        and p not in OVER_ALL_STEPS
    ]
)
_EXTRA: dict[str, dict[str, Any]] = {
    "pipeline": {"hidden": _PIPE_HIDDEN},
    "train": {"words": {"goal": GOAL_WORDS, "method": GOAL_WORDS}},
}
KINDS: dict[str, JobKind] = {
    name: JobKind(
        **{
            **row,
            "verb": tuple(row.get("verb", ())),
            "traits": functools.reduce(operator.or_, (Is[t] for t in row.get("traits", ())), Is(0)),
            "forms": tuple(row.get("forms", ())),
            "keys": frozenset(row.get("keys", ())),
            "hidden": frozenset(row.get("hidden", ())),
            **_EXTRA.get(name, {}),
        }
    )
    for name, row in _CATALOG["kinds"].items()
}
_PLAIN = JobKind()


def kind_of(name: Any) -> JobKind:
    return KINDS.get(name, _PLAIN) if isinstance(name, str) else _PLAIN


def job_kind(name: Any) -> JobKind:
    if not isinstance(name, str) or name not in KINDS:
        raise ActuatorRefusal(f"unknown kind {name!r}; a job is one of {sorted(KINDS)}")
    return KINDS[name]


class _BadLine(Exception):
    pass


def project_name(raw: Any, *, what: str = "project") -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ActuatorRefusal(f"{what} must be a string, not {type(raw).__name__}")
    cleaned = " ".join(raw.split())
    if len(cleaned) > PROJECT_LIMIT:
        raise ActuatorRefusal(f"{what} is {len(cleaned)} characters; the most is {PROJECT_LIMIT}")
    return cleaned or None


def train_suffix(name: str | None) -> str:
    suffix = Path(name or "source.jsonl").suffix.lower()
    if suffix not in TRAIN_SUFFIXES:
        raise ActuatorRefusal(f"source_name {name!r} does not end in one of {list(TRAIN_SUFFIXES)}")
    return suffix


def columns_flag(columns: Any) -> str:
    if not isinstance(columns, dict) or not all(
        isinstance(w, str) and w for pair in columns.items() for w in pair
    ):
        raise ActuatorRefusal('columns maps your columns to fields, e.g. {"question": "prompt"}')
    if any("," in w or "=" in w for pair in columns.items() for w in pair):
        raise ActuatorRefusal("column names cannot contain ',' or '=' in column mapping")
    return "--columns=" + ",".join(f"{k}={v}" for k, v in columns.items())


@functools.cache
def _parser() -> argparse.ArgumentParser:
    from actuator.cli._main import build_parser

    def refuse(message: str) -> None:
        raise _BadLine(message)

    root = build_parser()
    stack = [root]
    while stack:
        p = stack.pop()
        setattr(p, "error", refuse)
        for a in p._actions:
            if isinstance(a, argparse._SubParsersAction):
                stack.extend(a.choices.values())
    return root


def parse_argv(argv: list[str]) -> argparse.Namespace:
    try:
        return _parser().parse_args(argv)
    except _BadLine as exc:
        raise ActuatorRefusal(f"The command line does not take this request: {exc}") from None


def _act_type(a: argparse.Action) -> tuple[str, list[Any] | None]:
    if a.nargs == 0:
        return "switch", None
    if a.dest in flags.flagged():
        br = flags.kinds(a.dest)
        choices = words({"anyOf": br})
        if choices:
            return "choice", choices
        ts = {b.get("type") for b in br}
        return ("number" if ts and ts <= {"integer", "number"} else "text"), None
    if a.choices:
        return "choice", list(a.choices)
    return ("number" if a.type in (int, float) else "text"), None


@functools.cache
def _options(kind: str) -> dict[str, tuple[argparse.Action, dict[str, Any]]]:
    spec = KINDS[kind]
    parser = _parser()
    for w in (x for x in spec.verb if not x.startswith("-")):
        subs = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
        parser = subs.choices[w]
    titles = {id(a): g.title for g in parser._action_groups for a in g._group_actions}
    fmt = parser._get_formatter()
    found: dict[str, tuple[argparse.Action, dict[str, Any]]] = {}
    for a in parser._actions:
        if not a.option_strings or a.help is argparse.SUPPRESS or a.dest == "help":
            continue
        flag = next((o for o in a.option_strings if o.startswith("--")), a.option_strings[0])
        if flag in SERVER_FLAGS or flag in spec.hidden:
            continue
        name = flag.lstrip("-").replace("-", "_")
        shape, choices = _act_type(a)
        others = [o.lstrip("-").replace("-", "_") for o in a.option_strings if o != flag]
        if a.dest in flags.flagged():
            others += [a.dest, *about(flags.flagged()[a.dest].field).was]
        default: Any = None
        if a.default is not argparse.SUPPRESS:
            val = list(a.default) if isinstance(a.default, tuple) else a.default
            try:
                json.dumps(val)
                default = val
            except (TypeError, ValueError):
                default = str(val)
        entry: dict[str, Any] = {
            "name": name,
            "flag": flag,
            "keys": [o for o in others if not o.startswith("no_")],
            "type": shape,
            "choices": choices,
            "default": default,
            "help": " ".join(fmt._expand_help(a).split()) if a.help else None,
            "group": titles.get(id(a)),
        }
        wmap = spec.words.get(name, CHOICE_WORDS.get(name, {}))
        known = [c for c in choices or () if str(c) in wmap] if wmap else []
        if known:
            first = {wmap[str(c)]: c for c in reversed(known)}
            entry["choices"] = [c for c in known if first[wmap[str(c)]] == c]
            entry["choice_words"] = {str(c): wmap[str(c)] for c in known}
        found[name] = (a, entry)
    if spec.is_train and "goal" in found:
        found.pop("method", None)
    if spec.pauses and "preset" in found:

        def tok_words(n: int) -> str:
            for sz, unit in ((1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
                if n >= sz:
                    v = n / sz
                    s = f"{v:.0f}" if v >= 10 else f"{v:.1f}".rstrip("0").rstrip(".")
                    return f"about {s} {unit} tokens"
            return f"{n} tokens"

        found["preset"][1]["choice_words"] = {
            n: tok_words(sum(v for k, v in p.items() if k.endswith("_tokens")))
            for n, p in PRESETS.items()
        }
    return found


def options(kind: str) -> list[dict[str, Any]]:
    job_kind(kind)
    return [dict(entry) for _, entry in _options(kind).values()]


def _flag_argv(a: argparse.Action, flag: str, name: str, value: Any) -> list[str]:
    if a.nargs == 0:
        if not isinstance(value, bool):
            raise ActuatorRefusal(f"{name} is true or false, not {value!r}")
        if isinstance(a, argparse.BooleanOptionalAction):
            return [flag if value else "--no-" + flag[2:]]
        return [flag] if value else []
    if a.nargs == "?" and isinstance(value, bool):
        return [flag] if value else []
    spread = a.nargs in ("*", "+")
    if isinstance(value, list) and not (spread or isinstance(a, argparse._AppendAction)):
        if a.dest not in flags.flagged():
            raise ActuatorRefusal(f"{name} takes one value, not a list")
        return [f"{flag}={json.dumps(value)}"]
    texts = [
        json.dumps(v) if isinstance(v, (bool, dict, list)) else str(v)
        for v in (value if isinstance(value, list) else [value])
    ]
    return [flag, *texts] if spread else [f"{flag}={t}" for t in texts]


def _numbers(name: str, values: list[Any]) -> list[str]:
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        raise ActuatorRefusal(f"{name} must be a list of numbers")
    return [str(v) for v in values]


def option_argv(kind: str, body: dict[str, Any]) -> list[str]:
    spec = KINDS[kind]
    known = _options(kind)
    aliases = {k: name for name, (_, e) in known.items() for k in e["keys"]}
    body = {n if n in known else aliases.get(n, n): v for n, v in body.items()}
    own = RESERVED | spec.keys | ({spec.source} & {"artifact", "model", "recipe", "job"})
    by_method = spec.is_train and "goal" in known
    unknown = sorted(
        n for n in body if n not in known and n not in own and not (by_method and n == "method")
    )
    if unknown:
        art = "An" if kind[0] in "aeiou" else "A"
        listed = " or ".join(map(repr, unknown))
        raise ActuatorRefusal(
            f"{art} {kind} job does not take {listed}; see GET /v0/jobs/options?kind={kind}.",
            code="setting_unknown",
            facts={"kind": kind, "settings": unknown},
        )
    argv: list[str] = []
    for name, value in body.items():
        if name in own or value is None:
            continue
        if name not in known:
            if isinstance(value, (bool, dict, list)):
                raise ActuatorRefusal(f"method takes one value, not {value!r}")
            argv.append(f"--method={value}")
            continue
        action, entry = known[name]
        if name == "columns" and isinstance(value, dict):
            argv.append(columns_flag(value))
        elif spec.is_train and name == "mix_weights" and isinstance(value, list):
            argv.append("--mix-weights=" + ",".join(_numbers(name, value)))
        elif spec.source == "adapters" and name == "weights" and value == []:
            raise ActuatorRefusal("weights must be a list of numbers")
        else:
            if spec.source == "adapters" and name == "weights":
                if isinstance(value, list):
                    value = _numbers(name, value)
                elif isinstance(value, str) and "," in value:
                    value = [p.strip() for p in value.split(",") if p.strip()] or [value]
            argv += _flag_argv(action, entry["flag"], name, value)
    return argv


def _named_form(body: dict[str, Any]) -> str | None:
    off = (None, False)
    return next(
        (
            f
            for f in EXPORT_FORMATS
            if body.get(f) not in off or body.get(f.replace("-", "_")) not in off
        ),
        None,
    )


def export_form(body: dict[str, Any]) -> str:
    form = _named_form(body) or body.get("format") or "gguf"
    if form not in EXPORT_FORMATS:
        raise ActuatorRefusal(f"format {form!r} is not one of {list(EXPORT_FORMATS)}")
    return form


def command_words(kind: str, body: dict[str, Any]) -> list[str]:
    out = list(KINDS[kind].verb)
    if KINDS[kind].is_export and _named_form(body) is None:
        out.append(f"--{export_form(body)}")
    return out


def resolve_examples(body: dict[str, Any]) -> None:
    for k in ("data", "eval_data", "calibration_data"):
        val = body.get(k)
        if isinstance(val, str) and val.startswith(EXAMPLE):
            body[k] = example(val)


def is_frozen_harness_opt(body: Mapping[str, Any]) -> bool:
    return body.get("harness_opt") in ("gepa", "skillopt") and body.get("coopt") in (None, "off")


def _clean(raw: Any, name: str, what: str) -> str:
    cleaned = raw.strip() if isinstance(raw, str) else ""
    if not cleaned or any(c in cleaned for c in "\x00\n\r"):
        raise ActuatorRefusal(f"{name} {raw!r} is not a valid {what}")
    return cleaned


def _local_gguf(path: Path) -> str | None:
    resolved = path.resolve()
    ok = path.is_file() and {path.suffix.lower(), resolved.suffix.lower()} == {".gguf"}
    return str(resolved) if ok else None


def _readable(raw: Any) -> str:
    if not isinstance(raw, str) or not Path(raw).expanduser().is_file():
        raise ActuatorRefusal(f"source_path {raw!r} is not a file this server can read")
    return str(Path(raw).expanduser().resolve())


def _validate_gguf_file_arg(raw: Any, *, field: str = "gguf_file") -> str:
    if not isinstance(raw, str):
        raise ActuatorRefusal(f"{field} must be a .gguf filename or relative shard path")
    cleaned = _clean(raw, field, ".gguf filename")
    if (
        cleaned.startswith(("/", "\\", "~"))
        or PureWindowsPath(cleaned).drive
        or ".." in re.split(r"[\\/]", cleaned)
        or not cleaned.lower().endswith(".gguf")
    ):
        raise ActuatorRefusal(f"{field} {raw!r} is not a valid .gguf filename")
    return cleaned


def _validate_local_gguf_file(raw: Any) -> str:
    found = _local_gguf(Path(_clean(raw, "base_gguf", ".gguf file path")).expanduser())
    if found is None:
        raise ActuatorRefusal(f"base_gguf {raw!r} is not a local .gguf file this server can read")
    return found


def _validate_model_source(kind: str, source_key: str, raw: str) -> str:
    forms = kind_of(kind).forms
    cleaned = _clean(raw, source_key, "path or identifier")
    path = Path(cleaned).expanduser()
    if path.is_dir():
        return str(path.resolve())
    if "gguf" in forms:
        found = _local_gguf(path)
        if found is not None:
            return found
    if "hub" in forms and ".." not in cleaned.split("/") and quantize.is_hub_repo_id(cleaned):
        return cleaned
    accepted = (
        "a model directory, .gguf file, or Hugging Face Hub ID"
        if "gguf" in forms
        else "a directory or Hugging Face Hub ID"
        if "hub" in forms
        else "a directory"
    )
    raise ActuatorRefusal(f"{source_key} {raw!r} is not {accepted} this server can read")


def _validate_pipeline_recipe_source(raw: Any) -> str:
    if not raw or not isinstance(raw, str):
        raise ActuatorRefusal("give recipe, a pipeline YAML path or catalog recipe id")
    cleaned = _clean(raw, "recipe", "path or catalog recipe id")
    path = Path(cleaned).expanduser()
    if path.is_file():
        return str(path.resolve())
    if not cleaned.startswith(("/", "./", "../", "~", "\\")) and ".." not in cleaned.split("/"):
        with suppress(ActuatorRefusal):
            return str(fetch_catalog(cleaned).resolve())
    raise ActuatorRefusal(f"recipe {raw!r} is not a readable YAML file or catalog recipe id")


def _source(kind: str, body: dict[str, Any], folder: Path) -> tuple[str | None, str | None]:
    spec = KINDS[kind]
    pasted = any(body.get(k) is not None for k in _PASTED)
    if spec.source in ("artifact", "model"):
        raw = body.get(spec.source)
        if not raw or not isinstance(raw, str):
            raise ActuatorRefusal(f"give {spec.source}, the model path or id for {kind}")
        if spec.forms:
            return _validate_model_source(kind, spec.source, raw), None
        path = Path(raw).expanduser()
        return (str(path.resolve()) if path.exists() else raw), None
    if spec.source == "documents" and body.get("documents") is not None and not pasted:
        if not Path(str(body["documents"])).expanduser().exists():
            raise ActuatorRefusal(f"documents {body['documents']!r} is not readable")
        gen = {k: body[k] for k in ("backend", "model", "endpoint") if body.get(k) is not None}
        gen["max_new_tokens"] = body.get("max_new_tokens") or DOCUMENT_TOKENS
        try:
            GenerateSpec(**gen)
        except ValueError as exc:
            errs = getattr(exc, "errors", list)()
            said = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in errs)
            msg = said or " ".join(str(exc).split())
            raise ActuatorRefusal(f"Invalid document generation settings: {msg}") from None
        return str(folder / "source.yaml"), yaml.safe_dump(gen, sort_keys=False)

    def one_of(*keys: str) -> tuple[str, Any]:
        given = [(k, body[k]) for k in keys if body.get(k) is not None]
        if len(given) != 1:
            raise ActuatorRefusal(f"give exactly one of {', '.join(keys[:-1])} and {keys[-1]}")
        return given[0]

    if spec.source == "concept":
        from actuator.server.routes_data import corpus_spec

        key, value = one_of("spec_yaml", "source_text", "source_path")
        text = Path(_readable(value)).read_text(encoding="utf-8") if key == "source_path" else value
        return str(folder / "concept.yaml"), corpus_spec(text)[1]
    if spec.source == "provider":
        name = str(body.get("source") or "").strip()
        if not name:
            raise ActuatorRefusal("corpus-pull requires source")
        if name.lower() != "jsonl":
            return name, None
        raw = body.get("source_path")
        if not raw or not Path(str(raw)).expanduser().exists():
            raise ActuatorRefusal(f"source_path {raw!r} is not readable")
        return str(Path(str(raw)).expanduser().resolve()), None
    other_map = {
        "recipe": ("recipe",),
        "datasets": ("source_hub",),
        "adapters": ("lora_soup", "super_adapter"),
    }
    other = other_map.get(spec.source, ())
    key, value = one_of(*other, *_PASTED)
    if spec.source == "adapters" and key in other:
        return None, None
    if key == "recipe":
        return _validate_pipeline_recipe_source(value), None
    if key == "source_text":
        suffix = train_suffix(body.get("source_name")) if spec.has(Is.ROWS) else ".yaml"
        return str(folder / f"source{suffix}"), value
    if key == "source_hub":
        return str(value), None
    path = Path(str(value)).expanduser()
    if spec.is_train and path.is_dir():
        agentic = any(body.get(k) for k in ("harness", "harness_opt", "coopt"))
        if agentic or (path / "tasks").is_dir() or any(path.glob("*/task.toml")):
            return f"harbor:{path.resolve()}", None
    return _readable(value), None


def job_request(
    kind: str, body: dict[str, Any], folder: Path
) -> tuple[str | None, str | None, list[str]]:
    """Source argument, pasted file text (if any), and CLI flags for a job request."""
    spec = KINDS[kind]
    source, text = _source(kind, body, folder)
    asked = dict(body)
    argv: list[str] = []
    if (spec.is_train or spec.has(Is.RECIPE)) and asked.get("gguf_file") is not None:
        asked["gguf_file"] = _validate_gguf_file_arg(asked["gguf_file"])
    if spec.is_train:
        mode = asked.get("mode")
        if mode is not None:
            if mode not in named.modes():
                raise ActuatorRefusal(f"mode {mode!r} is not one of {sorted(named.modes())}")
            argv.append(f"--{mode}")
        named.compose([n for n in (mode, asked.get("recipe")) if isinstance(n, str)])
        overrides = asked.get("overrides") or {}
        if isinstance(overrides, dict) and overrides.get("gguf_file") is not None:
            gguf = _validate_gguf_file_arg(overrides["gguf_file"], field="overrides.gguf_file")
            overrides = {**overrides, "gguf_file": gguf}
        model = asked.get("model")
        if model is not None:
            if not isinstance(model, str):
                raise ActuatorRefusal(f"model {model!r} is not a valid path or id")
            asked["model"] = _validate_model_source(kind, "model", model)
        argv += flags.argv(overrides)
        more = asked.get("more_sources") or []
        if not isinstance(more, list) or not all(isinstance(m, str) and m for m in more):
            raise ActuatorRefusal("more_sources must be a list of non-empty dataset paths/ids")
        for src in more:
            argv += ["--data", src]
    elif spec.is_export and asked.get("base_gguf") is not None:
        asked["base_gguf"] = _validate_local_gguf_file(asked["base_gguf"])
    elif spec.source == "provider":
        for key, flag in _PULLED.items():
            val = asked.get(key)
            for item in val if isinstance(val, list) else [val]:
                if isinstance(item, str) and item.strip():
                    argv.append(f"{flag}={item.strip()}")
    argv += option_argv(kind, asked)
    if spec.is_export:
        form = export_form(asked)
        words_argv = [*command_words(kind, asked), str(source), *argv, "--out", str(folder)]
        args = parse_argv(words_argv)
        artifact._refuse_misplaced_flags(args)
        quantize.gguf_types(args.quant)
        if form == "lora-gguf" or (form in WEIGHT_FORMATS and form != "merged"):
            model = compat.ModelTraits(
                args.artifact, "adapter" if form == "lora-gguf" else "merged"
            )
            compat.check(
                f"export_{form}",
                model=model,
                options=artifact._asked(args)[1],
                draft=True,
                looks_up=False,
            ).raise_if_incompatible()
    if spec.has(Is.CORPUS) and "--json" not in argv:
        argv.append("--json")
    return source, text, argv
