"""The commands of ``actuator``, the codes they exit with, and how they read and refuse a recipe."""

from pathlib import Path
from typing import Any

from actuator.runtime import launch
from actuator.errors import ActuatorRefusal, write_refusal
from actuator.recipes.catalog import fetch_catalog
from actuator.recipes.schema import read_document

EXIT_OK = 0
EXIT_REFUSED = 2
EXIT_BLOCKED = 2
EXIT_CRASH = 3
EXIT_INDETERMINATE = 4


def record_refusal(exc: BaseException) -> None:
    if not launch.inside_launch():
        write_refusal(exc)


def find_recipe(named: str | Path) -> Path:
    """The recipe file ``named``, or the one a catalog id names."""
    path = Path(named).expanduser()
    if path.is_file():
        return path
    try:
        return fetch_catalog(str(named))
    except ActuatorRefusal as exc:
        why = str(exc).split(" Use list_catalog()")[0].strip().rstrip(".")
        raise ActuatorRefusal(
            f"{named}: no such file, and not a catalog recipe ({why}). Give a path to a recipe "
            "YAML, or a catalog id from `actuator recipes list`. Nothing was run."
        ) from None


def read_recipe(path: str | Path, *, strict: bool = True) -> dict[str, Any]:
    """A recipe file's document; not ``strict``, an unreadable file reads as an empty one."""
    if strict and not Path(path).is_file():
        raise ActuatorRefusal(f"{path}: no such file. Give a path to a recipe YAML.")
    try:
        return dict(read_document(Path(path)))
    except ActuatorRefusal:
        if strict:
            raise
        return {}
