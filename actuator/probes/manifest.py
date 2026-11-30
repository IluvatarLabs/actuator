"""This repository's own pack manifest — the first-party packs, declared.

One pack interface for first-party and third-party components alike, and no privileged
"core controllers" tier: that would fork the audit/shadow/checkpoint guarantees
into two code paths, and the guarantees are the product.

The shipped probe packs are declared here rather than found by listing a directory
inside the wheel, which is a discovery path only a first-party pack can be on. This
module is what the ``actuator.packs`` entry point in this repository's
``pyproject.toml`` resolves to — so the built-in packs and a pip-installed
third-party pack are found, parsed, refused and rendered by exactly the same code
(:mod:`actuator.packs.discovery`).

**The declaration is explicit.** A pack
directory that ships without being named here provides nothing, and one named here
without shipping is refused on verification. Deriving the list from the directory
would put a first-party-only discovery path back inside the registry.

Stdlib only, and it imports nothing from :mod:`actuator.probes` — the package
``__init__`` derives its own pack list from the registry, so a manifest that
reached back into it would be a cycle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["MANIFEST", "PACKS_ROOT", "PACKS_ROOT_NAME"]

PACKS_ROOT_NAME = "packs"
PACKS_ROOT = Path(__file__).resolve().parent / PACKS_ROOT_NAME
"""Where the shipped pack directories live. Also reachable through the registry as
``base_dir / manifest.root``; this constant is what the *extraction scripts* and
the manifest itself are written against."""

MANIFEST: dict[str, Any] = {
    "schema": "actuator.pack/v1",
    "name": "actuator-probes",
    "version": "1.0",
    "summary": "Actuator's shipped probe sets and executable control packs.",
    "root": PACKS_ROOT_NAME,
    "runtime": "actuator.packs.builtin:BUILTIN_PACKS",
    "requires_actuator": ">=0.0.1",
    "provides": {
        "probes": ["format-invariants", "gsm8k-mini", "refusals", "squad-json-mini"],
        "sensors": ["episode_cost", "grad_norm_zstats", "task_losses", "violation"],
        "laws": ["ifc_pi", "nupi", "rebalance", "stooke_pid", "threshold"],
        "knobs": ["grad_clip", "loss_weight", "task_weights"],
        "recipes": [
            "constrained-opt",
            "multi-loss-balance",
            "safe-rl",
            "spike-guard",
        ],
    },
}
"""The first-party manifest.

``summary`` says what the packs *contain*, not how a model does on them: this
string is printed by ``actuator packs list`` and is scanned by the same
capability-claim patterns every third-party manifest is
(:mod:`actuator.packs.claims`).
"""
