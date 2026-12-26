# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Project names and reusable example files derived from Studio job records."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from actuator.recipes import train
from actuator.server.jobs.kinds import PROJECT_LIMIT, Is, kind_of


def project_of(job: Any) -> str:
    req = job.request or {}
    given = job.project or req.get("project")
    if isinstance(given, str) and given.strip():
        return " ".join(given.split())[:PROJECT_LIMIT]
    by = kind_of(job.kind).project_by
    unnamed: tuple[str, ...] = ("source",)

    def stem(raw: Any) -> str | None:
        text = raw.strip() if isinstance(raw, str) else ""
        if text.startswith(train.EXAMPLE):
            return "Sample"
        part = Path(text.split("@")[0]).stem
        return None if not part or part in unnamed else part[:PROJECT_LIMIT]

    if by == "scored":
        found = stem(req.get("data"))
        if found is not None:
            return found
        for key in ("pack", "eval"):
            raw = req.get(key) or []
            vals = raw if isinstance(raw, list) else [raw]
            names = [str(n).strip() for n in vals if str(n).strip()]
            if names:
                return ", ".join(names)[:PROJECT_LIMIT]
        unnamed = ("source", "export-native", "export-adapter")
    if by == "model folder" and job.source.strip():
        leaf = Path(job.source.split("@")[0].rstrip("/\\")).name
        return leaf[:PROJECT_LIMIT] or "Default Project"
    first = next((req[k] for k in ("source_name", "source_hub", "source_path") if req.get(k)), None)
    return next(filter(None, (stem(r) for r in (first, job.source))), "Default Project")


def examples(jobs: list[Any]) -> list[dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for job in jobs:
        kind = kind_of(job.kind)
        req = job.request or {}
        made = {"job_id": job.id, "kind": job.kind}
        if kind.has(Is.DATA) and job.source:
            name = req.get("source_name") or Path(job.source.split("@")[0]).name
            out.setdefault(job.source, {"path": job.source, "name": name, **made})
        elif kind.has(Is.CORPUS) and job.status == "finished" and job.exit_code == 0:
            base = str(req.get("name") or req.get("source") or job.kind).strip()
            base = Path(base).stem if re.search(r"[\\/]", base) else base
            for split in ("train", "heldout", "corpus"):
                path = Path(job.report) / f"{split}.jsonl"
                if path.is_file() and not path.is_symlink():
                    real = str(path.resolve())
                    label = f"{base}-{path.name}" if base else path.name
                    out.setdefault(real, {"path": real, "name": label, **made, "split": split})
    return list(out.values())
