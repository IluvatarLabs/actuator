"""The capability-claim patterns — a rule about the text a pack's manifest carries.

Everything extendable is a pip-installable pack, so the registry lists text written by
**somebody else** — a manifest's ``summary`` is rendered by ``actuator packs list`` on an
operator's terminal, and a pack advertising *"outperforms the baseline"* through Actuator's
own listing is the overclaim these patterns refuse.

A rule enforced at runtime has to be library code, so the patterns live here;
:func:`actuator.packs.manifest.parse_manifest` applies them to a manifest's ``name`` and
``summary``.

Stdlib only: a manifest is validated on machines with no trainer stack.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

__all__ = ["FORBIDDEN_CLAIMS", "claims_in", "first_claim_in"]

FORBIDDEN_CLAIMS: tuple[str, ...] = (
    # Patterns, not literals: each catches the inflected and spaced forms a fixed
    # substring misses.
    r"outperform\w*",
    r"better\s+than",
    r"\bimprove(s|d|ment|ments)?\b",
    # Broad on purpose. A closed list of verbs before it would spare the flow stage
    # named `baseline` and miss comparative sentences built on any other verb; a
    # third-party manifest has no reason to name Actuator's `baseline` flow stage.
    r"\bbaselines?\b",
    r"state[\s-]of[\s-]the[\s-]art",
    r"\bsota\b",
    r"accuracy\s+gain",
    r"preserv\w*\s+capabilit\w*",
    r"\d+(\.\d+)?\s*x\s+(faster|lower|higher|better|more)",
    r"\bbeats?\b",
    r"\bsuperior\b",
    r"\bvs\.?\s+(the\s+)?(control|stock|vanilla)",
    r"\bspeed[\s-]?up\b",
    # Narrowed to a competitor object: "x wins over y" is also ordinary English
    # for precedence (an override table, an argument), and a tripwire that fires
    # on correct prose gets disabled rather than obeyed.
    r"\bwins?\s+(against|over)\s+(the\s+)?(baseline|control|stock|vanilla|competitor)",
)
"""Every pattern a user-facing surface may not match.

Compiled per call rather than at import: this list is walked over a handful of
short strings per pack, and a module-level compiled tuple would be mutable global
state in a package that is otherwise pure.
"""


def claims_in(text: str) -> tuple[str, ...]:
    """Every forbidden pattern ``text`` matches, in declaration order.

    Returns the *patterns*, not the matches, because the caller renders a refusal
    naming the rule that was broken — a message quoting only the offending phrase
    leaves the author guessing which rule they hit.
    """
    lowered = (text or "").lower()
    return tuple(p for p in FORBIDDEN_CLAIMS if re.search(p, lowered))


def first_claim_in(fields: Iterable[tuple[str, str]]) -> tuple[str, str, str] | None:
    """``(field name, matched pattern, the offending excerpt)`` for the first hit.

    Takes ``(name, text)`` pairs so a refusal can name the manifest key, which is
    the same discipline ``RecipeValidationError`` applies to a recipe: a refusal
    naming a symbol the author never wrote is a refusal they cannot act on.
    """
    for name, text in fields:
        lowered = (text or "").lower()
        for pattern in FORBIDDEN_CLAIMS:
            hit = re.search(pattern, lowered)
            if hit is not None:
                start = max(0, hit.start() - 40)
                return name, pattern, lowered[start : hit.end() + 40].strip()
    return None
