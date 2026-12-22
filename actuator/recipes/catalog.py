"""Production recipe catalog lookup and copy helpers.

Reads ``recipes/catalog/index.json`` and resolves individual recipe YAML files
by catalog ID (for example ``sft/qwen3-4b-qlora``) or unique stem
(``qwen3-4b-qlora``).
"""

from __future__ import annotations

import difflib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = ["CATALOG_DIR_ENV", "catalog_root", "fetch_catalog", "list_catalog"]

CATALOG_DIR_ENV = "ACTUATOR_CATALOG_DIR"
_INDEX_NAME = "index.json"


def catalog_root() -> Path:
    """Return the directory containing ``recipes/catalog/index.json``."""
    candidates: list[Path] = []
    override = os.environ.get(CATALOG_DIR_ENV)
    if override:
        override_path = Path(override).expanduser()
        candidates.extend([override_path, override_path / "recipes" / "catalog"])

    package_root = Path(__file__).resolve().parents[2]
    candidates.extend(
        [
            package_root / "recipes" / "catalog",
            Path(__file__).resolve().parent / "catalog_data",
            Path.cwd() / "recipes" / "catalog",
        ]
    )
    for parent in Path.cwd().resolve().parents:
        candidates.append(parent / "recipes" / "catalog")

    for candidate in candidates:
        if (candidate / _INDEX_NAME).is_file():
            return candidate
    raise ActuatorRefusal(
        "recipe catalog not found: expected recipes/catalog/index.json, packaged catalog_data, "
        f"or a directory under {CATALOG_DIR_ENV}."
    )


def _load_index() -> tuple[Path, list[dict[str, Any]]]:
    root = catalog_root()
    index_path = root / _INDEX_NAME
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ActuatorRefusal(
            f"recipe catalog index {index_path} could not be read: {exc}"
        ) from exc
    recipes = payload.get("recipes") if isinstance(payload, dict) else None
    if not isinstance(recipes, list):
        raise ActuatorRefusal(f"recipe catalog index {index_path} is missing a 'recipes' list.")
    entries = [dict(entry) for entry in recipes if isinstance(entry, dict)]
    return root, entries


def _resolve_entry_path(root: Path, entry: dict[str, Any]) -> Path:
    raw_path = str(entry.get("path") or "")
    rel = Path(raw_path)
    trimmed = raw_path.removeprefix("recipes/catalog/")
    # Index paths are stored relative to repo root ("recipes/catalog/..."), or relative to root.
    repo_root = (
        root.parent.parent if root.name == "catalog" and root.parent.name == "recipes" else root
    )
    for candidate in (
        repo_root / rel,
        root / rel,
        root / trimmed,
        root / f"{entry.get('id', '')}.yaml",
    ):
        if candidate.is_file():
            return candidate.resolve()
    raise ActuatorRefusal(
        f"catalog recipe {entry.get('id')!r} points to missing file {raw_path!r}."
    )


def list_catalog(category: str | None = None) -> list[dict[str, Any]]:
    """Return catalog entries from ``recipes/catalog/index.json``.

    When *category* is provided (for example ``"sft"``, ``"preference"``, ``"rl"``,
    ``"vision"``, ``"distill"``, or ``"transform"``), filter case-insensitively to
    that category.
    """
    _, entries = _load_index()
    if category is None:
        return entries
    wanted = category.strip().lower()
    if not wanted:
        return entries
    known = sorted(
        {str(entry.get("category", "")).lower() for entry in entries if entry.get("category")}
    )
    if wanted not in known:
        raise ActuatorRefusal(
            f"Unknown catalog category {category!r}; available categories: {', '.join(known)}."
        )
    return [entry for entry in entries if str(entry.get("category", "")).lower() == wanted]


def fetch_catalog(recipe_id: str, dest: Path | None = None) -> Path:
    """Resolve a catalog recipe YAML by ID and optionally copy it to *dest*.

    Matches exact catalog IDs (``sft/qwen3-4b-qlora``), normalized IDs without a
    ``.yaml`` suffix, or a unique recipe stem (``qwen3-4b-qlora``). When *dest*
    is omitted, returns the resolved source path inside ``recipes/catalog``.
    When *dest* is provided, copies the recipe there (into ``dest/<name>.yaml`` if
    *dest* is an existing directory) and returns the destination path.
    """
    query = recipe_id.strip().removesuffix(".yaml").lstrip("/")
    if not query:
        raise ActuatorRefusal("recipe_id must be a non-empty catalog recipe identifier.")

    root, entries = _load_index()
    by_id = {str(entry.get("id", "")): entry for entry in entries if entry.get("id")}

    entry = by_id.get(query)
    if entry is None:
        # Match case-insensitively on full ID.
        lower = query.lower()
        exact_ci = [item for rid, item in by_id.items() if rid.lower() == lower]
        if len(exact_ci) == 1:
            entry = exact_ci[0]
    if entry is None:
        # Match unique basename / stem across categories.
        stem = query.rsplit("/", 1)[-1].lower()
        stem_matches = [
            item for rid, item in by_id.items() if rid.rsplit("/", 1)[-1].lower() == stem
        ]
        if len(stem_matches) == 1:
            entry = stem_matches[0]
        elif len(stem_matches) > 1:
            choices = ", ".join(sorted(str(item["id"]) for item in stem_matches))
            raise ActuatorRefusal(
                f"catalog recipe {recipe_id!r} is ambiguous; choose one of: {choices}."
            )
    if entry is None:
        suggestions = difflib.get_close_matches(query, list(by_id), n=3, cutoff=0.45)
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        raise ActuatorRefusal(
            f"unknown catalog recipe {recipe_id!r}.{hint} "
            "Use list_catalog() to see all available recipes."
        )

    source = _resolve_entry_path(root, entry)
    if dest is None:
        return source

    target = Path(dest).expanduser()
    if target.exists() and target.is_dir():
        target = target / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target.resolve()
