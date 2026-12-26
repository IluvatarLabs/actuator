"""``actuator``: the command line. It is quiet by default, and ``--verbose`` prints every detail.

A mistake in what was asked exits 2 with a sentence, never a traceback; a defect in Actuator exits 3.
"""

from typing import Any

__all__ = ["build_parser", "main"]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from actuator.cli import _main

    return getattr(_main, name)
