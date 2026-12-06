"""Documents as text: PDF, Word, Markdown and plain text, through Microsoft's markitdown.

``actuator data generate --documents PATH`` turns a document, or a folder of them, into rows
through the generation step (``actuator.recipes.data.generate``); this module reads the text.
markitdown is the ``[documents]`` extra, imported inside :func:`texts` and named
when absent, so the data tier still imports with no extra. Each document becomes Markdown
(``MarkItDown().convert(path).markdown``, markitdown 0.1.9 ``_markitdown.py:322-366``,
``_base_converter.py:5-40``); PDF needs its ``pdf`` extra and Word its ``docx`` extra, which
markitdown names when they are missing.
"""

from __future__ import annotations

from pathlib import Path

from actuator.data.rows import DataRefusal

__all__ = ["SUFFIXES", "texts"]

SUFFIXES = (".pdf", ".docx", ".md", ".markdown", ".txt")
"""The documents read: PDF, Word, Markdown and plain text."""


def texts(path: str | Path) -> list[str]:
    """The text of each document at ``path``: the one file, or every document in the folder
    (not its subfolders), in name order; a document with no text is left out. Refused, in a
    sentence naming the file, where nothing can be read."""
    path = Path(path).expanduser()
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
        if not files:
            raise DataRefusal(
                f"{path}: holds no document to read ({', '.join(SUFFIXES)} files); put the "
                f"documents in this folder, or name one file"
            )
    elif path.is_file():
        if path.suffix.lower() not in SUFFIXES:
            raise DataRefusal(
                f"{path}: reads PDF, Word, Markdown and text documents ({', '.join(SUFFIXES)}), "
                f"not {path.suffix or 'a file with no extension'}"
            )
        files = [path]
    else:
        raise DataRefusal(f"{path}: no such file or folder")
    try:
        from markitdown import MarkItDown, MarkItDownException
    except ImportError:
        from actuator.errors import install_command

        raise DataRefusal(
            "reading documents needs markitdown, which comes with the documents extra: "
            f"{install_command('documents')}",
            code="addon_missing",
            facts={"addon": "documents"},
            remedies=(
                {"addon": "documents"},
                {"command": install_command("documents")},
            ),
        ) from None
    reader = MarkItDown()
    out = []
    for file in files:
        try:
            text = reader.convert(file).markdown
        except (MarkItDownException, OSError) as exc:
            reason = " ".join(str(exc).split())
            raise DataRefusal(f"{file}: could not be read as a document: {reason}") from None
        if text.strip():
            out.append(text.strip())
    if not out:
        raise DataRefusal(f"{path}: no text could be read from it")
    return out
