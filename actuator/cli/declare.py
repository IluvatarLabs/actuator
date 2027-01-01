"""Declarative CLI flag tables (dicts or classes) read by argparse and the Python SDK."""

from __future__ import annotations

import argparse
import dataclasses
import types
import typing
from collections.abc import Mapping
from dataclasses import MISSING
from typing import Any

FlagTable = Mapping[str, Any] | type


class Flag:
    """One argparse argument; ``default`` infers action/type (``False`` -> switch, ``[]`` -> append)."""

    def __init__(
        self,
        help: str | None = None,
        default: Any = MISSING,
        metavar: str | None = None,
        *,
        names: tuple[str, ...] | None = (),
        group: str | None = None,
        **options: Any,
    ) -> None:
        self.names = names
        self.group = group
        self.options = options
        options["help"] = help
        if metavar is not None:
            options["metavar"] = metavar
        if default is False:
            options.update(action="store_true", default=False)
        elif isinstance(default, type):
            options["type"] = default
        elif default == [] and "nargs" not in options:
            options.update(action="append", default=[])
        elif default is not MISSING:
            options["default"] = default
            if type(default) in (int, float):
                options["type"] = type(default)

    def add_to(self, target: Any, dest: str, when: str = "", **unsaid: Any) -> None:
        options = {**unsaid, **self.options}
        if when:
            options["help"] = when + options["help"]
        if self.names is None:
            target.add_argument(dest, **options)
        else:
            names = self.names or (f"--{dest.replace('_', '-')}",)
            target.add_argument(*names, dest=dest, **options)


flag = Flag


def arg(help: str | None = None, **options: Any) -> Flag:
    return Flag(help, names=None, **options)


def as_json(help: str = "emit structured JSON output") -> Flag:
    return Flag(help, False, names=("--json",))


def flags_of(*tables: FlagTable) -> dict[str, Flag]:
    out: dict[str, Flag] = {}
    for table in tables:
        items = table.items() if isinstance(table, Mapping) else vars(table).items()
        for dest, item in items:
            if isinstance(item, Flag):
                out[dest] = item
    return out


def schema_fields(schema: Any) -> dict[str, dict[str, Any]]:
    hints = typing.get_type_hints(schema)
    found: dict[str, dict[str, Any]] = {}
    for item in dataclasses.fields(schema):
        hint = hints[item.name]
        kinds = typing.get_args(hint) if isinstance(hint, types.UnionType) else (hint,)
        number = next((k for k in (int, float) if k in kinds), None)
        spec: dict[str, Any] = (
            {"action": "store_true"}
            if hint is bool
            else ({} if number is None else {"type": number})
        )
        if item.default is not MISSING:
            spec["default"] = item.default
        found[item.name] = spec
    return found


def register(target: Any, *tables: FlagTable, defaults: Any = None, when: str = "") -> None:
    fields = {} if defaults is None else schema_fields(defaults)
    for dest, item in flags_of(*tables).items():
        item.add_to(target, dest, when, **fields.get(dest, {}))


def given(args: argparse.Namespace, *tables: FlagTable) -> dict[str, Any]:
    return {dest: getattr(args, dest) for dest in flags_of(*tables)}


def typed_flags(args: argparse.Namespace, *names: str) -> list[str]:
    return [
        f"--{name.replace('_', '-')}"
        for name in names
        if getattr(args, name) is not None and getattr(args, name) is not False
    ]


def taken(options: dict[str, Any], *tables: FlagTable) -> argparse.Namespace:
    own = {dest: item.options.get("default") for dest, item in flags_of(*tables).items()}
    unknown = options.keys() - own.keys()
    if unknown:
        raise TypeError(f"got an unexpected keyword argument {min(unknown)!r}")
    return argparse.Namespace(**(own | options))


def add_actions(
    parser: argparse.ArgumentParser, dest: str, actions: dict[str, tuple[Any, ...]]
) -> None:
    sub = parser.add_subparsers(dest=dest, required=True)
    for name, (help_text, *tables) in actions.items():
        register(sub.add_parser(name, help=help_text), *tables)
