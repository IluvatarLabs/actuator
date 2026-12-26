"""The YAML header at the top of a Markdown file, between two lines of ``---``."""

from __future__ import annotations

import re
from typing import Any

_HEADER = re.compile(
    r"\A\ufeff?---[ \t]*\r?\n(.*?)^---[ \t]*(?:\r?\n|\Z)", re.DOTALL | re.MULTILINE
)


def split_front_matter(text: str) -> tuple[Any, str]:
    """What the header holds and the text after it, or ``None`` and all of ``text`` when there is no
    header. A header that is not YAML raises ``yaml.YAMLError``."""
    import yaml

    found = _HEADER.match(text)
    if found is None:
        return None, text
    held = yaml.safe_load(found[1])
    return {} if held is None else held, text[found.end() :]
