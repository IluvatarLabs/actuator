"""Ready-to-edit native workflow templates, shipped inside the wheel.

``pyproject.toml``'s ``packages = ["actuator"]`` line ships every file under the
package, which is the same mechanism the probe packs rely on — so these YAML
files reach an installed user with no extra packaging machinery, and
``tests/test_packaging.py`` pins that they actually land in the wheel.

A template is deliberately NOT runnable as written: every ``sha256`` is a
placeholder the operator replaces with the digest of their real file — by
running ``actuator lock`` over the filled-in document (the primary path), or
by the per-pin one-liners each template documents as the fallback. That is why
this is not an ``actuator init`` scaffold — ``init``'s contract is that the
thing it writes already works.
"""

from __future__ import annotations

from importlib import resources

from actuator.errors import ActuatorRefusal

__all__ = ["available", "read"]


def available() -> tuple[str, ...]:
    """Derived from the shipped ``*.yaml`` files, never a hand-written list.

    A template added to this directory without touching code is listable and
    emittable immediately; a hand-copy here would make it silently invisible.
    """
    return tuple(
        sorted(
            entry.name[: -len(".yaml")]
            for entry in resources.files(__package__).iterdir()
            if entry.name.endswith(".yaml")
        )
    )


def read(name: str) -> str:
    names = available()
    if name not in names:
        raise ActuatorRefusal(
            f"unknown workflow template {name!r}; available: {', '.join(names)}. "
            f"Emit one with `actuator workflow-template <name>`."
        )
    return (resources.files(__package__) / f"{name}.yaml").read_text()
