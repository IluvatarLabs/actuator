"""Standalone payload applier embedded dynamically into synthesized Harbor ``solution/solve.sh`` scripts."""

from __future__ import annotations

import base64
import json
import os
import pathlib
import re
import sys


def _safe_target(ws: pathlib.Path, rel: str, seg_re: re.Pattern[str]) -> pathlib.Path:
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel:
        raise ValueError(f"unsafe relative path: {rel!r}")
    parts = rel.split("/")
    for part in parts:
        if part in ("", ".", "..", ".git") or part.startswith("-") or not seg_re.fullmatch(part):
            raise ValueError(f"unsafe path segment: {rel!r}")
    target = (ws / pathlib.PurePosixPath(*parts)).resolve()
    if os.path.commonpath([str(ws), str(target)]) != str(ws) or target == ws:
        raise ValueError(f"path escapes workspace: {rel!r}")
    return target


def _apply_payload(workspace_arg: str) -> None:
    ws = pathlib.Path(workspace_arg).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    seg_re = re.compile(r"^[A-Za-z0-9._-]+$")
    payload = json.loads(base64.b64decode(os.environ["PAYLOAD_BASE64"]).decode("utf-8"))
    for item in payload.get("writes", []):
        dest = _safe_target(ws, item["path"], seg_re)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(base64.b64decode(item["b64"]))
    for rel in payload.get("deletes", []):
        dest = _safe_target(ws, rel, seg_re)
        if dest.exists() and not dest.is_dir():
            dest.unlink()


if __name__ == "__main__":
    _apply_payload(sys.argv[1])
