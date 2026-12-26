"""``actuator search`` — Optuna-driven hyperparameter search with honest dev/unseen selection.

Stdlib at import; Optuna is imported lazily inside :func:`actuator.search.driver.run_search`.
"""

from __future__ import annotations

from typing import Any

__all__ = ["contamination", "split_items"]


def __getattr__(name: str) -> Any:
    if name == "contamination":
        from actuator.data.rows import contamination

        return contamination
    if name == "split_items":
        from actuator.search.driver import split_items

        return split_items
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
