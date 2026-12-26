# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""``actuator serve`` — FastAPI + SSE Job API and local web studio backend."""

from __future__ import annotations

import importlib

__all__ = ["JobAPIServer", "JobStore", "create_app"]
_LAZY = {"JobAPIServer": "api", "create_app": "api", "JobStore": "jobs"}


def __getattr__(name: str):
    mod = _LAZY.get(name)
    if mod:
        return getattr(importlib.import_module(f"actuator.server.{mod}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
