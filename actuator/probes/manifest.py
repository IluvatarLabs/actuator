"""Built-in probe pack manifest for Actuator.

Declares the shipped probe packs explicitly so pack directories under ``packs/``
are discovered deterministically without importing any ML libraries.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["MANIFEST", "PACKS_ROOT", "PACKS_ROOT_NAME", "SHIPPED_PACKS"]

PACKS_ROOT_NAME = "packs"
PACKS_ROOT = Path(__file__).resolve().parent / PACKS_ROOT_NAME
"""Where the shipped probe pack directories live."""

SHIPPED_PACKS: tuple[str, ...] = (
    "format-invariants",
    "gsm8k-mini",
    "refusals",
    "squad-json-mini",
)

MANIFEST: dict[str, Any] = {
    "schema": "actuator.pack/v1",
    "name": "actuator-probes",
    "version": "2.0",
    "summary": "Actuator's shipped deterministic probe packs.",
    "root": PACKS_ROOT_NAME,
    "requires_actuator": ">=0.2.0",
    "provides": {
        "probes": list(SHIPPED_PACKS),
    },
}
