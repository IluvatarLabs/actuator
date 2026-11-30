"""The named recipes' one source: the files and the recipe grammar's fields."""

from __future__ import annotations

from pathlib import Path

from actuator.recipes.named import markdown_table

USAGE = Path(__file__).resolve().parents[2] / "docs" / "usage.md"
BEGIN = "<!-- generated: actuator/recipes/named markdown_table(); tests/recipes/test_named.py compares -->\n"
END = "<!-- end generated -->"


def test_the_docs_table_is_the_one_the_files_and_the_schema_generate() -> None:
    """Consumer: the reader of docs/usage.md choosing a named recipe or a key. Failure: the
    table says a named recipe sets a value, or a key does a thing, that the files and the
    schema no longer say, because one was edited and not the other."""
    text = USAGE.read_text()
    block = text[text.index(BEGIN) + len(BEGIN) : text.index(END)]
    assert block == markdown_table(), f"paste this between the markers:\n{markdown_table()}"
