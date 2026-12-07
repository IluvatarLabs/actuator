# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""``actuator serve`` — the FastAPI + SSE Job API and local web studio backend.

In-process fast endpoints (recipe preview, validation, doctor, explain, model catalog,
warm adapter-toggled streaming chat) keep interactive latency low, while GPU training,
export, strict evaluation, merge, abliteration, and document generation run in isolated
worker subprocesses managed by :class:`actuator.server.jobs.JobStore`.
"""

from __future__ import annotations

__all__ = ["JobAPIServer", "JobStore", "create_app"]


def __getattr__(name: str):
    if name in ("JobAPIServer", "create_app"):
        from actuator.server import api

        return getattr(api, name)
    if name == "JobStore":
        from actuator.server import jobs

        return jobs.JobStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
