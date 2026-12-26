"""The recipe catalog: where it is, what it lists, and copying one recipe out of it."""

from __future__ import annotations

import difflib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

CATALOG_DIR_ENV = "ACTUATOR_CATALOG_DIR"


def catalog_root() -> Path:
    """The folder ``ACTUATOR_CATALOG_DIR`` names, this checkout's catalog, or the installed one."""
    here = Path(__file__).resolve()
    places = [here.parents[2] / "recipes" / "catalog", here.with_name("catalog_data")]
    named = os.environ.get(CATALOG_DIR_ENV)
    if named:
        own = Path(named).expanduser()
        places = [own, own / "recipes" / "catalog", *places]
    for place in places:
        if (place / "index.json").is_file():
            return place
    raise ActuatorRefusal(
        f"recipe catalog not found: expected recipes/catalog/index.json or {CATALOG_DIR_ENV}."
    )


def _entries(root: Path) -> list[dict[str, Any]]:
    index = root / "index.json"
    try:
        listed = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(f"recipe catalog index {index} unreadable: {exc}") from exc
    recipes = listed.get("recipes") if isinstance(listed, dict) else None
    if not isinstance(recipes, list):
        raise ActuatorRefusal(f"recipe catalog index {index} is missing a 'recipes' list.")
    return [entry for entry in recipes if isinstance(entry, dict)]


def list_catalog(category: str | None = None) -> list[dict[str, Any]]:
    entries = _entries(catalog_root())
    wanted = (category or "").strip().lower()
    known = sorted({str(e["category"]).lower() for e in entries if e.get("category")})
    if wanted and wanted not in known:
        raise ActuatorRefusal(
            f"Unknown catalog category {category!r}; available: {', '.join(known)}."
        )
    return [e for e in entries if not wanted or str(e.get("category", "")).lower() == wanted]


def _named(recipe_id: str, known: list[str]) -> str:
    """The catalog id a user means: the id itself, in any case, or its last part alone."""
    asked = recipe_id.strip().removesuffix(".yaml").lstrip("/")
    if not asked:
        raise ActuatorRefusal("recipe_id must be a non-empty catalog recipe identifier.")
    low = asked.lower()
    last = low.rpartition("/")[2]
    same = [name for name in known if name.lower() == low]
    same = same or [name for name in known if name.lower().rpartition("/")[2] == last]
    if len(same) > 1:
        raise ActuatorRefusal(
            f"catalog recipe {recipe_id!r} is ambiguous; choose one of: {', '.join(sorted(same))}."
        )
    if not same:
        close = difflib.get_close_matches(asked, known, n=3, cutoff=0.45)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ActuatorRefusal(f"unknown catalog recipe {recipe_id!r}.{hint}")
    return same[0]


def fetch_catalog(recipe_id: str, dest: Path | None = None) -> Path:
    """The file of one catalog recipe, or a copy of it at ``dest``."""
    root = catalog_root()
    paths = {str(e["id"]): str(e.get("path") or "") for e in _entries(root) if e.get("id")}
    name = _named(recipe_id, [*paths])
    source = root / paths[name].removeprefix("recipes/catalog/")
    if not source.is_file():
        raise ActuatorRefusal(f"catalog recipe {name!r} points to missing file {paths[name]!r}.")
    if dest is None:
        return source.resolve()
    target = Path(dest).expanduser()
    target = target / source.name if target.is_dir() else target
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target.resolve()
