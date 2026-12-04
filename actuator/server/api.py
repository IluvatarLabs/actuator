"""FastAPI + SSE backend for ``actuator serve`` and the Actuator Studio web/desktop app.

Interactive endpoints (recipe preview, validation, doctor, explain, model catalog,
data preview, warm adapter-toggled streaming chat) execute in-process for sub-50 ms
responsiveness. Heavy GPU jobs run in isolated worker subprocesses via :class:`JobStore`.

Security defaults to loopback-only with per-start constant-time token verification
(``Authorization: Bearer <token>`` or ``HttpOnly; SameSite=Lax`` cookie), ``Host`` and
``Origin`` validation, and strict finite JSON serialization (non-finite floats encoded
as ``null``). Remote attach is strictly opt-in (``allow_remote=True``) and still
enforces the bearer token on every route.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import importlib.metadata
import ipaddress
import json
import math
import mimetypes
import os
import re
import secrets
import shlex
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections.abc import AsyncIterator, Iterable
from contextlib import suppress
from http import cookies
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from actuator.errors import ActuatorRefusal, plain_error, refusal_record
from actuator.server.addons import AddonManager
from actuator.server.chat import ChatSessionManager, detect_local_models, inspect_chat_artifact
from actuator.server.jobs import (
    COMMANDS,
    JobStore,
    NotFinished,
    job_request,
    tail_file,
    train_suffix,
)

try:
    from fastapi import Request, UploadFile
except ModuleNotFoundError:  # pragma: no cover - optional [app] extra
    Request = Any  # type: ignore[assignment,misc]
    UploadFile = Any  # type: ignore[assignment,misc]

DOCUMENTS = (
    "actuator.receipt/v1",
    "actuator.workflow-qualification.v1",
    "actuator.search/v1",
    "actuator.brief/v1",
    "actuator.refusal/v1",
)

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self' http: https:"
)

UPLOAD_EXTENSIONS = frozenset(
    {
        ".jsonl",
        ".json",
        ".csv",
        ".parquet",
        ".txt",
        ".md",
        ".pdf",
        ".docx",
        ".pptx",
        ".xlsx",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
    }
)
DOCUMENT_EXTENSIONS = frozenset({".pdf", ".docx", ".pptx", ".xlsx", ".md", ".txt"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
DEFAULT_MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB

_TAURI_ORIGINS = frozenset(
    {"tauri://localhost", "http://tauri.localhost", "https://tauri.localhost"}
)

_DTYPE_BYTES = (
    dict.fromkeys(("F64", "I64", "U64"), 8)
    | dict.fromkeys(("F32", "I32", "U32"), 4)
    | dict.fromkeys(("F16", "BF16", "I16", "U16"), 2)
    | dict.fromkeys(("F8_E4M3", "F8_E5M2", "I8", "U8", "BOOL"), 1)
)
_SEARCHED_TAGS = ("text-generation", "image-text-to-text")


class _NotFound(Exception):
    pass


class _PayloadTooLarge(Exception):
    pass


def _require_server_deps() -> tuple[Any, Any]:
    """Import FastAPI and Uvicorn cleanly, raising an actionable refusal if missing."""
    try:
        import fastapi
        import uvicorn
    except ModuleNotFoundError as exc:
        raise ActuatorRefusal(
            f"The Actuator server requires {exc.name}. Install the app extras: "
            "pip install 'actuator-train[app]' (fastapi, uvicorn, python-multipart)."
        ) from None
    return fastapi, uvicorn


def _is_loopback(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False


def unauthorized(open_file: Path | None, info_file: Path | None, *, browser: bool) -> str:
    """Actionable message when a request omits the server token."""
    if not browser:
        held = "" if info_file is None else f": the `token` in {info_file}, which only you can read"
        return (
            f"This needs the key the server made when it started, sent as `Authorization: "
            f"Bearer <key>`{held}."
        )
    where = f", or open the file {open_file}," if open_file is not None else ""
    return (
        f"This page needs the key the server made when it started. Paste the address the "
        f"server printed then (it ends in ?token= and the key) into a browser on this "
        f"computer{where} or stop the server and start it again with `actuator ui`."
    )


def _finite(value: Any) -> Any:
    """Replace non-finite floats (NaN/Inf) with ``None`` so JSON stays RFC 8259 compliant."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _json_bytes(value: Any) -> bytes:
    return json.dumps(_finite(value), allow_nan=False).encode("utf-8")


def _error(code: str, reason: str, *, refusal: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"error": {"code": code, "reason": reason}}
    if refusal is not None:
        payload["refusal"] = refusal
    return payload


def _sse_frame(event: str, data: Any) -> bytes:
    encoded = json.dumps(_finite(data), allow_nan=False)
    return f"event: {event}\ndata: {encoded}\n\n".encode("utf-8")


def _static_root() -> Path:
    return Path(str(resources.files("actuator.ui") / "static")).resolve()


def _static_file(relative: str) -> tuple[bytes, str]:
    root = _static_root()
    cleaned = relative.lstrip("/") or "index.html"
    target = (root / cleaned).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise _NotFound(f"no web app file {relative!r}")
    mime = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
    return target.read_bytes(), mime


def _after(value: str | None) -> int:
    given = "0" if value is None else value
    if not given.isdecimal():
        raise ActuatorRefusal(
            f"after is a row number, 0 or more (the `next` the previous read answered), not {given!r}"
        )
    return int(given)


def _log(job: dict[str, Any], path: Path, after: int) -> dict[str, Any]:
    finished = job["status"] == "finished"
    text = path.read_bytes().decode("utf-8", "replace") if path.is_file() else ""
    lines = text.split("\n")
    tail = lines.pop()
    if tail and finished:
        lines.append(tail)
    return {
        "lines": [line.rstrip("\r").rsplit("\r", 1)[-1] for line in lines[after:]],
        "next": len(lines),
    }


def _rows(path: Path, after: int) -> dict[str, Any]:
    text = path.read_bytes().decode("utf-8", "replace") if path.is_file() else ""
    complete = text.split("\n")[:-1]
    parsed = []
    for line in complete[after:]:
        if not line.strip():
            continue
        with suppress(ValueError):
            parsed.append(json.loads(line))
    return {"rows": parsed, "next": len(complete)}


def _events(report: Path, after: int) -> dict[str, Any]:
    audit_file = report / "audit.jsonl"
    try:
        from actuator.audit.log import read_audit_log

        rows = read_audit_log(audit_file).rows
        return {"events": list(rows[after:]), "next": len(rows)}
    except Exception:
        data = _rows(audit_file, after)
        return {"events": data["rows"], "next": data["next"]}


def _receipt_summary(job: dict[str, Any]) -> dict[str, Any]:
    """Read and cryptographically verify a finished job's receipt before reporting any outcome."""
    empty: dict[str, Any] = {
        "outcome": None,
        "verified": None,
        "integrity_problems": [],
        "heldout": None,
        "generation_sanity": None,
    }
    report = Path(job["report"])
    if job["status"] != "finished" or not (report / "receipt.json").is_file():
        return empty
    try:
        from actuator.audit.narrate import heldout_outcome
        from actuator.audit.receipt import read_receipt, verify_receipt
        from actuator.eval.stats import ALPHA

        document = read_receipt(report)
        _, problems = verify_receipt(report, document)
    except Exception as exc:  # noqa: BLE001
        return {
            "outcome": "unverified",
            "verified": False,
            "integrity_problems": [f"{type(exc).__name__}: {exc}"],
            "heldout": None,
            "generation_sanity": None,
        }
    if problems:
        return {
            "outcome": "unverified",
            "verified": False,
            "integrity_problems": list(problems),
            "heldout": None,
            "generation_sanity": None,
        }

    block = document.get("heldout")
    if not isinstance(block, dict):
        gate_status = dict(document.get("ship_gate") or {}).get("status")
        return {
            "outcome": "generation_warning" if gate_status == "generation_warning" else None,
            "verified": True,
            "integrity_problems": [],
            "heldout": None,
            "generation_sanity": None,
        }

    alpha = dict(document.get("ship_gate") or {}).get("alpha", ALPHA)
    outcome = heldout_outcome(block, alpha=alpha)
    better = int(block.get("better") or 0)
    worse = int(block.get("worse") or 0)
    same = int(block.get("ties") or 0)
    total = int(block.get("n") or (better + worse + same))
    heldout_summary = {
        "metric": block.get("metric"),
        "better": better,
        "worse": worse,
        "same": same,
        "ties": same,
        "total": total,
        "n": total,
        "p_value": block.get("p_value"),
        "delta": block.get("delta"),
        "mean_delta": block.get("mean_delta"),
        "verdict": block.get("verdict"),
    }
    sanity_raw = block.get("generation_sanity")
    generation_sanity = dict(sanity_raw) if isinstance(sanity_raw, dict) else None
    return {
        "outcome": outcome,
        "verified": True,
        "integrity_problems": [],
        "heldout": heldout_summary,
        "generation_sanity": generation_sanity,
    }


def _outcome(job: dict[str, Any]) -> str | None:
    return _receipt_summary(job)["outcome"]


def _shown_job(job: dict[str, Any] | None, job_id: str | None = None) -> dict[str, Any]:
    if job is None:
        raise _NotFound(f"no job {job_id}")
    info = _receipt_summary(job)
    shown: dict[str, Any] = {
        **job,
        "outcome": info["outcome"],
        "verified": info["verified"],
    }
    if info["heldout"] is not None:
        shown["heldout"] = info["heldout"]
    if info["generation_sanity"] is not None:
        shown["generation_sanity"] = info["generation_sanity"]
    if info["integrity_problems"]:
        shown["integrity_problems"] = info["integrity_problems"]
    return shown


def _shown_projects(store: JobStore) -> list[dict[str, Any]]:
    projects = store.projects()
    enriched: list[dict[str, Any]] = []
    for proj in projects:
        latest_id = proj.get("latest_finished")
        latest_outcome = None
        latest_verified = None
        latest_heldout = None
        latest_sanity = None
        if latest_id:
            latest_job = store.get(latest_id)
            if latest_job is not None:
                info = _receipt_summary(latest_job)
                latest_outcome = info["outcome"]
                latest_verified = info["verified"]
                latest_heldout = info["heldout"]
                latest_sanity = info["generation_sanity"]
        item = {
            **proj,
            "latest_outcome": latest_outcome,
            "latest_verified": latest_verified,
        }
        if latest_heldout is not None:
            item["latest_heldout"] = latest_heldout
        if latest_sanity is not None:
            item["latest_generation_sanity"] = latest_sanity
        enriched.append(item)
    return enriched


def _documents(job: dict[str, Any], refusal_file: Path) -> dict[str, Any]:
    report = Path(job["report"])
    refusal = None
    if job["exit_code"] not in (None, 0) and refusal_file.is_file():
        try:
            refusal = json.loads(refusal_file.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ActuatorRefusal(f"{refusal_file} is not a refusal record: {exc}") from None
        if not isinstance(refusal, dict):
            raise ActuatorRefusal(f"{refusal_file} is not a refusal record: it holds no object")

    receipt = qualification = search = None
    verified: bool | None = None
    outcome: str | None = None
    if (report / "receipt.json").is_file():
        from actuator.audit.receipt import read_receipt, verify_receipt

        try:
            receipt = read_receipt(report)
            problems = verify_receipt(report, receipt)[1]
            receipt["integrity_problems"] = problems
            receipt["verified"] = len(problems) == 0
        except Exception as exc:  # noqa: BLE001
            receipt = {
                "schema": None,
                "integrity_problems": [f"{type(exc).__name__}: {exc}"],
                "verified": False,
            }
        summary = _receipt_summary(job)
        verified = summary["verified"]
        outcome = summary["outcome"]
        if isinstance(receipt, dict):
            receipt["outcome"] = outcome

    if (report / "qualification.json").is_file():
        with suppress(OSError, ValueError):
            qualification = json.loads((report / "qualification.json").read_text(encoding="utf-8"))

    if (report / "search.json").is_file():
        try:
            from actuator.search.document import read_search

            search = read_search(report)
        except Exception:
            with suppress(OSError, ValueError):
                search = json.loads((report / "search.json").read_text(encoding="utf-8"))

    recipe = None
    for name in ("recipe.yaml",):
        written = report / name
        if written.is_file():
            recipe = written.read_text(encoding="utf-8")
            break
    return {
        "receipt": receipt,
        "qualification": qualification,
        "search": search,
        "refusal": refusal,
        "recipe": recipe,
        "verified": verified,
        "outcome": outcome,
    }


def _explain_in_process(report: Path) -> dict[str, Any]:
    """Explain a run, search, or workflow report entirely in-process (zero CLI subprocesses)."""
    from actuator.audit import narrate

    has_receipt = (report / "receipt.json").is_file()
    if not has_receipt and (report / "qualification.json").is_file():
        try:
            document = json.loads((report / "qualification.json").read_text(encoding="utf-8"))
            status = document.get("status")
            code = 0 if status == "qualified" else (4 if status == "indeterminate" else 2)
            summary = f"qualification status: {status or 'unknown'}"
            return {
                "exit_code": 2 if document.get("integrity_problems") else code,
                "lines": [summary],
                "document": {**document, "plain": [summary]},
            }
        except Exception as exc:
            return {"exit_code": 2, "lines": [f"error: {exc}"], "document": None}

    if not has_receipt and (report / "search.json").is_file():
        try:
            from actuator.search import cli as search_cli
            from actuator.search.document import explain_search_dir, render_search_plain

            lines, document = explain_search_dir(report)
            plain = render_search_plain(document)
            code = 2 if document.get("integrity_problems") else search_cli.exit_code(document)
            return {
                "exit_code": code,
                "lines": list(lines),
                "document": {**document, "plain": plain},
            }
        except Exception as exc:
            return {"exit_code": 2, "lines": [f"error: {exc}"], "document": None}

    if not has_receipt:
        refused_file = report / "refused.txt"
        if refused_file.is_file():
            reason = refused_file.read_text(encoding="utf-8").strip()
            return {
                "exit_code": 2,
                "lines": [f"The run was refused and ended with no receipt: {reason}"],
                "document": None,
            }
        return {
            "exit_code": 2,
            "lines": [f"No receipt found in {report}"],
            "document": None,
        }

    try:
        from actuator.audit.receipt import read_receipt, render_receipt, verify_receipt

        brief = narrate.compile_brief(report)
        document = read_receipt(report)
        checked, verify_problems = verify_receipt(report, document)
        problems = [*brief.evidence, *dict(brief.audit_chain).get("problems", ())]
        if not problems and verify_problems:
            problems = list(verify_problems)
        document["integrity_problems"] = problems
        lines = render_receipt(document, verbose=False) + checked
        warning = [narrate.PLAIN_UNVERIFIED] if problems else []
        plain = [*warning, *narrate.render_receipt_plain(document)]
        payload = {**brief.as_dict(), "plain": plain}
        if problems:
            exit_code = 2
            lines.append(
                "Integrity check failed: one or more recorded evidence files no longer match."
            )
        elif dict(document.get("ship_gate") or {}).get("blocks_export"):
            exit_code = 2
        else:
            exit_code = 0
        return {"exit_code": exit_code, "lines": lines, "document": payload}
    except ActuatorRefusal as exc:
        return {"exit_code": 2, "lines": [str(exc)], "document": None}
    except Exception as exc:
        return {"exit_code": 2, "lines": [f"{type(exc).__name__}: {exc}"], "document": None}


def _validate_in_process(body: dict[str, Any]) -> dict[str, Any]:
    """Validate a YAML recipe in-process without spawning a subprocess."""
    import yaml

    source_text = body.get("source_text")
    source_path = body.get("source_path")
    if (source_text is None) == (source_path is None):
        raise ActuatorRefusal("give exactly one of source_text or source_path to validate")

    if source_path is not None:
        path = Path(str(source_path)).expanduser()
        if not path.is_file():
            raise ActuatorRefusal(f"source_path {source_path!r} is not a file this server can read")
        raw_text = path.read_text(encoding="utf-8")
        source_label = str(path.resolve())
    else:
        if not isinstance(source_text, str):
            raise ActuatorRefusal("source_text must be a YAML string")
        raw_text = source_text
        source_label = "<recipe.yaml>"

    try:
        parsed_yaml = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        ref = refusal_record(ActuatorRefusal(f"Invalid YAML syntax: {exc}"))
        return {
            "ok": False,
            "valid": False,
            "errors": [str(exc)],
            "warnings": [],
            "summary": None,
            "refused": ref,
        }

    if not isinstance(parsed_yaml, dict):
        msg = "Recipe YAML must be a mapping (key: value object) at the top level."
        return {
            "ok": False,
            "valid": False,
            "errors": [msg],
            "warnings": [],
            "summary": None,
            "refused": refusal_record(ActuatorRefusal(msg)),
        }

    warnings: list[str] = []
    try:
        from actuator.recipes.schema import parse_recipe

        recipe = parse_recipe(parsed_yaml, source=source_label)
        # Optionally run flow validation when present.
        with suppress(ImportError):
            from actuator.recipes.flows import validate_document

            _compiled, report = validate_document(recipe)
            if report is not None and hasattr(report, "warnings"):
                warnings.extend(str(w) for w in getattr(report, "warnings", ()))
            if report is not None and not getattr(report, "ok", True):
                errs = [str(e) for e in getattr(report, "errors", ())] or ["Validation failed."]
                return {
                    "ok": False,
                    "valid": False,
                    "errors": errs,
                    "warnings": warnings,
                    "summary": None,
                    "refused": refusal_record(ActuatorRefusal(errs[0])),
                }
        raw_transform = parsed_yaml.get("transform")
        raw_kind = raw_transform.get("kind") if isinstance(raw_transform, dict) else None
        model_name = getattr(recipe, "model", None) or parsed_yaml.get("model")
        method_name = getattr(getattr(recipe, "transform", None), "kind", None) or raw_kind
        return {
            "ok": True,
            "valid": True,
            "errors": [],
            "warnings": warnings,
            "summary": {
                "model": model_name,
                "method": method_name,
                "keys": sorted(parsed_yaml.keys()),
            },
            "refused": None,
        }
    except ActuatorRefusal as exc:
        return {
            "ok": False,
            "valid": False,
            "errors": [str(exc)],
            "warnings": warnings,
            "summary": None,
            "refused": refusal_record(exc),
        }
    except Exception as exc:
        plain = plain_error(exc) or f"{type(exc).__name__}: {exc}"
        return {
            "ok": False,
            "valid": False,
            "errors": [plain],
            "warnings": warnings,
            "summary": None,
            "refused": refusal_record(ActuatorRefusal(plain)),
        }


def _build_cli_command(source_display: str, flags: list[str]) -> str:
    tokens = ["actuator", "train", source_display, *flags]
    return " ".join(shlex.quote(tok) for tok in tokens)


def _train_preview_in_process(body: dict[str, Any]) -> dict[str, Any]:
    """Run train recipe compilation in-process (zero CLI subprocess, zero stale tempdirs)."""
    from actuator.cli import _main as cli_main

    with tempfile.TemporaryDirectory(prefix="actuator-preview-") as tmp:
        folder = Path(tmp)
        source, text, flags = job_request("train", body, folder)
        assert source is not None
        if text is not None:
            Path(source).write_text(text, encoding="utf-8")
            display_source = body.get("source_name") or Path(source).name
        else:
            display_source = source
        out_dir = str(folder / "out")

        preview: dict[str, Any] = dict.fromkeys(
            ("recipe", "settings", "split", "command", "out", "estimate", "refused")
        )
        parser = cli_main.build_parser()
        argv = [*COMMANDS["train"], source, *flags, "--dry-run", "--json", "--out", out_dir]
        try:
            parsed_args = parser.parse_args(argv)
        except SystemExit:
            raise ActuatorRefusal(
                "One or more training options were not recognized by the recipe builder."
            ) from None

        try:
            with contextlib.redirect_stdout(sys.stderr):
                cli_main._train(parsed_args, preview)
        except ActuatorRefusal as exc:
            preview["refused"] = refusal_record(exc)
        except Exception as exc:
            plain = plain_error(exc)
            if plain is None:
                raise
            preview["refused"] = refusal_record(ActuatorRefusal(plain))

        # Rewrite temporary preview paths in YAML so users get a clean runnable recipe.
        if isinstance(preview.get("recipe"), str):
            recipe_yaml = preview["recipe"]
            recipe_yaml = recipe_yaml.replace(str(folder / "out" / "data" / "train.jsonl"), display_source)
            recipe_yaml = recipe_yaml.replace(str(folder) + os.sep, "")
            preview["recipe"] = recipe_yaml
        preview["command"] = _build_cli_command(display_source, flags)
        preview["out"] = None
        return preview


def _hub() -> Any:
    try:
        import huggingface_hub
    except ModuleNotFoundError:
        raise ActuatorRefusal(
            "This needs huggingface_hub, which the trl extra installs: pip install 'actuator-train[trl]'"
        ) from None
    return huggingface_hub


def _hub_call(function: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return function(*args, **kwargs)
    except Exception as exc:
        plain = plain_error(exc)
        if plain is None:
            raise
        raise ActuatorRefusal(plain) from exc


def _hub_models(search: str, filter_: str | None = None) -> dict[str, Any]:
    hub = _hub()
    if not search.strip():
        raise ActuatorRefusal("give search, words in the name of the model to look for")
    found = _hub_call(
        lambda: sorted(
            (
                model
                for tag in _SEARCHED_TAGS
                for model in hub.list_models(
                    search=search.strip(),
                    filter=filter_ or None,
                    pipeline_tag=tag,
                    sort="downloads",
                    limit=20,
                    expand=["downloads", "likes", "gated", "sha", "safetensors"],
                )
            ),
            key=lambda model: (model.downloads is not None, model.downloads or 0),
            reverse=True,
        )[:20]
    )
    models = []
    for model in found:
        counts = dict(getattr(model.safetensors, "parameters", None) or {})
        size = (
            sum(n * _DTYPE_BYTES[dtype] for dtype, n in counts.items())
            if counts and set(counts) <= set(_DTYPE_BYTES)
            else None
        )
        models.append(
            {
                "id": model.id,
                "revision": model.sha,
                "downloads": model.downloads,
                "likes": model.likes,
                "gated": bool(model.gated),
                "parameters": getattr(model.safetensors, "total", None),
                "size_bytes": size,
            }
        )
    return {"models": models}


def _hub_datasets(search: str) -> dict[str, Any]:
    hub = _hub()
    if not search.strip():
        raise ActuatorRefusal("give search, words in the name of the dataset to look for")
    found = _hub_call(
        lambda: list(
            hub.list_datasets(
                search=search.strip(),
                sort="downloads",
                limit=20,
                expand=["downloads", "likes", "gated", "sha"],
            )
        )
    )
    return {
        "datasets": [
            {
                "id": dataset.id,
                "revision": dataset.sha,
                "downloads": dataset.downloads,
                "likes": dataset.likes,
                "gated": bool(dataset.gated),
            }
            for dataset in found
        ]
    }


def _hub_dataset_parts(dataset: str, revision: str | None) -> dict[str, Any]:
    if not dataset.strip():
        raise ActuatorRefusal("give id, the Hub dataset (owner/name) whose parts to list")
    from actuator.data.rows import dataset_parts

    return {"configs": dataset_parts(dataset.strip(), revision=revision)}


def _hub_token() -> dict[str, Any]:
    hub = _hub()
    token = hub.get_token()
    if token is None:
        return {"saved": False, "name": None}
    try:
        name = hub.whoami(token=token, cache=True).get("name")
    except Exception:
        name = None
    return {"saved": True, "name": name}


def _hub_login(token: Any) -> dict[str, Any]:
    hub = _hub()
    from huggingface_hub.errors import HfHubHTTPError

    if not isinstance(token, str) or not token.strip():
        raise ActuatorRefusal(
            "give token, an access token from https://huggingface.co/settings/tokens"
        )
    try:
        hub.login(token=token.strip(), add_to_git_credential=False)
    except ValueError as exc:
        raise ActuatorRefusal(f"The Hugging Face Hub did not take this token: {exc}") from None
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if isinstance(exc, HfHubHTTPError) and status == 401:
            raise ActuatorRefusal(
                "The Hugging Face Hub did not take this token: it is not a valid token. Copy one "
                "from https://huggingface.co/settings/tokens and enter it again."
            ) from None
        plain = plain_error(exc)
        if plain is None:
            raise
        raise ActuatorRefusal(plain) from exc
    return _hub_token()


def _hub_logout() -> None:
    hub = _hub()
    try:
        hub.logout()
    except OSError as exc:
        if hub.get_token() is not None:
            raise ActuatorRefusal(" ".join(str(exc).split())) from None


def _disk(path: Path) -> dict[str, Any]:
    where = path
    while not where.exists() and where != where.parent:
        where = where.parent
    usage = shutil.disk_usage(where)
    return {"path": str(path), "free_bytes": usage.free, "total_bytes": usage.total}


def _cache(root: Path) -> dict[str, Any]:
    hub = _hub()
    from huggingface_hub import constants

    from actuator.recipes.memory import downloaded

    cache = Path(constants.HF_HUB_CACHE)
    try:
        info = _hub_call(hub.scan_cache_dir)
    except hub.CacheNotFound:
        repos, size = [], 0
    else:
        repos, size = [r for r in info.repos if r.repo_type == "model"], info.size_on_disk
    models = []
    for repo in sorted(repos, key=lambda r: r.size_on_disk, reverse=True):
        revisions = [
            revision.commit_hash
            for revision in sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
        ]
        models.append(
            {
                "id": repo.repo_id,
                "size_bytes": repo.size_on_disk,
                "revisions": revisions,
                "downloaded": [
                    commit for commit in revisions if downloaded(f"{repo.repo_id}@{commit}")
                ],
            }
        )
    return {
        "cache": str(cache),
        "size_bytes": size,
        "models": models,
        "disks": {"downloads": _disk(cache), "jobs": _disk(root)},
    }


def _data_preview(body: dict[str, Any]) -> Any:
    from actuator.data.rows import TARGETS, preview

    columns, method = body.get("columns") or None, body.get("goal")

    def _read(source: str | Path) -> Any:
        ans = {**preview(source, columns=columns, method=method), "targets": list(TARGETS)}
        return json.loads(json.dumps(ans, default=str))

    if body.get("source_text") is None:
        if not body.get("source"):
            raise ActuatorRefusal(
                "give source (a file on this computer or a Hub dataset id) or source_text (the rows themselves)"
            )
        return _read(str(body["source"]))
    name = Path(body.get("source_name") or "source.jsonl").name or "source.jsonl"
    train_suffix(name)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / name
        path.write_text(str(body["source_text"]), encoding="utf-8")
        try:
            return _read(path)
        except ActuatorRefusal as exc:
            raise ActuatorRefusal(str(exc).replace(folder + os.sep, "")) from None


def _sanitize_filename(filename: str | None) -> str:
    raw = Path(filename or "upload.jsonl").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    if not cleaned:
        cleaned = "upload.jsonl"
    return cleaned


def _upload_kind(suffix: str) -> str:
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in DOCUMENT_EXTENSIONS:
        return "document"
    return "dataset"


class ShutdownSignal:
    """Thread-safe signal that wakes active async SSE generators immediately on shutdown."""

    def __init__(self) -> None:
        self._flag = threading.Event()
        self._lock = threading.Lock()
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []

    @property
    def is_set(self) -> bool:
        return self._flag.is_set()

    def trigger(self) -> None:
        self._flag.set()
        with self._lock:
            waiters = list(self._waiters)
        for loop, ev in waiters:
            if not loop.is_closed():
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(ev.set)

    def subscribe(self) -> tuple[asyncio.AbstractEventLoop, asyncio.Event]:
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        with self._lock:
            if self._flag.is_set():
                ev.set()
            entry = (loop, ev)
            self._waiters.append(entry)
        return entry

    def unsubscribe(self, entry: tuple[asyncio.AbstractEventLoop, asyncio.Event]) -> None:
        with self._lock:
            with suppress(ValueError):
                self._waiters.remove(entry)


class _DoctorCache:
    """Short-TTL in-process cache for ``GET /v0/doctor`` to guarantee <50 ms responses."""

    def __init__(self, ttl_seconds: float = 5.0) -> None:
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._cached_at = 0.0
        self._cached: dict[str, Any] | None = None

    def get(self, root: Path, *, refresh: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if not refresh and self._cached is not None and (now - self._cached_at) < self._ttl:
                return dict(self._cached)
            from actuator.cli import _main as cli_main

            prev = os.environ.get("ACTUATOR_HOME")
            os.environ["ACTUATOR_HOME"] = str(root)
            try:
                report = cli_main._doctor()
            finally:
                if prev is None:
                    os.environ.pop("ACTUATOR_HOME", None)
                else:
                    os.environ["ACTUATOR_HOME"] = prev
            self._cached = dict(report)
            self._cached_at = time.monotonic()
            return dict(report)


def _parse_cookies(header: str, cookie_name: str) -> list[str]:
    pairs = (piece.partition("=") for piece in header.split(";"))
    return [value.strip() for name, _, value in pairs if name.strip() == cookie_name]


def _make_cookie(cookie_name: str, token: str) -> str:
    jar = cookies.SimpleCookie()
    jar[cookie_name] = token
    kept = jar[cookie_name]
    kept["httponly"] = True
    kept["samesite"] = "Lax"
    kept["path"] = "/"
    return kept.OutputString()


def create_app(
    store: JobStore,
    *,
    token: str | None = None,
    port: int = 8765,
    allow_remote: bool = False,
    allow_test_hosts: bool = False,
    max_upload_bytes: int | None = None,
    chat_manager: ChatSessionManager | None = None,
    addon_manager: AddonManager | None = None,
) -> Any:
    """Create the FastAPI ASGI application for Actuator."""
    fastapi, _ = _require_server_deps()
    from fastapi import FastAPI, File, Form
    from fastapi.responses import RedirectResponse, Response, StreamingResponse

    server_token = token or secrets.token_urlsafe(32)
    cookie_name = f"actuator-token-{port}"
    permit_test_hosts = bool(allow_test_hosts or os.environ.get("ACTUATOR_TEST_HOSTS") == "1")
    upload_limit = (
        max_upload_bytes
        if max_upload_bytes is not None
        else int(os.environ.get("ACTUATOR_MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES)))
    )

    chat = chat_manager or ChatSessionManager(store.admission_lock, store.has_active_jobs)
    addons = addon_manager or AddonManager(store.events)
    doctor_cache = _DoctorCache(ttl_seconds=5.0)
    shutdown_signal = ShutdownSignal()
    store.before_start = chat.free_for_job

    @contextlib.asynccontextmanager
    async def _lifespan(_app: Any) -> AsyncIterator[None]:
        try:
            yield
        finally:
            shutdown_signal.trigger()

    app = FastAPI(
        title="Actuator Job API",
        version="0.2.1",
        description=(
            "Local and remote-attachable API for Actuator Studio: in-process recipe preview, "
            "validation, hardware diagnostics, real-time SSE job streaming, multipart binary "
            "uploads, warm adapter-toggled Compare Chat, and 1-click add-on installation."
        ),
        openapi_url="/v0/openapi.json",
        docs_url=None,
        redoc_url=None,
        lifespan=_lifespan,
    )
    app.state.store = store
    app.state.token = server_token
    app.state.cookie_name = cookie_name
    app.state.allow_remote = allow_remote
    app.state.allow_test_hosts = permit_test_hosts
    app.state.chat = chat
    app.state.addons = addons
    app.state.shutdown_signal = shutdown_signal
    app.state.open_file = None
    app.state.info_file = None

    def _matches(given: str) -> bool:
        return hmac.compare_digest(given.encode("utf-8"), server_token.encode("utf-8"))

    def _has_valid_bearer(request: Request) -> bool:
        auth = request.headers.get("authorization", "")
        scheme, _, given = auth.partition(" ")
        return scheme.lower() == "bearer" and _matches(given.strip())

    def _is_same_origin(origin: str, host: str) -> bool:
        parsed = urlsplit(origin)
        return (
            parsed.scheme.lower() in ("http", "https")
            and bool(host)
            and parsed.netloc.lower() == host.lower()
        )

    def _is_cross_origin(request: Request) -> bool:
        origin = request.headers.get("origin")
        if origin is None or origin in _TAURI_ORIGINS:
            return False
        return not _is_same_origin(origin, request.headers.get("host", ""))

    def _authorized(request: Request) -> bool:
        if _has_valid_bearer(request):
            return True
        if not _is_cross_origin(request):
            cookie_vals = _parse_cookies(request.headers.get("cookie", ""), cookie_name)
            if any(_matches(val) for val in cookie_vals):
                return True
        # Allow ?token= for SSE EventSource clients (EventSource cannot set custom headers).
        if request.method == "GET" and request.url.path.endswith(("/events", "/stream")):
            qtok = request.query_params.get("token", "")
            if qtok and _matches(qtok):
                return True
        return False

    def _finite_response(payload: Any, status_code: int = 200) -> Response:
        return Response(
            content=_json_bytes(payload),
            status_code=status_code,
            media_type="application/json",
        )

    def _add_security_headers(response: Response, origin: str | None) -> Response:
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        if origin and (origin in _TAURI_ORIGINS or allow_remote):
            response.headers["Access-Control-Allow-Origin"] = origin
            if origin in _TAURI_ORIGINS:
                response.headers["Access-Control-Allow-Credentials"] = "true"
            response.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
            response.headers["Vary"] = "Origin"
        return response

    @app.middleware("http")
    async def security_middleware(request: Request, call_next: Any) -> Response:
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        hostname = urlsplit(f"//{host}").hostname if host else None

        # CORS preflight for Tauri desktop / opt-in remote attach
        if request.method == "OPTIONS" and origin and (origin in _TAURI_ORIGINS or allow_remote):
            resp = Response(status_code=204)
            return _add_security_headers(resp, origin)

        # Host check: loopback only unless allow_remote=True
        if (
            not allow_remote
            and not (permit_test_hosts and hostname in ("testserver", "testclient"))
            and not _is_loopback(hostname)
        ):
            resp = _finite_response(
                _error(
                    "refused",
                    f"Host {host!r} is not a loopback name and this server is bound to loopback",
                ),
                status_code=403,
            )
            return _add_security_headers(resp, origin)

        # Origin check for state-changing requests
        if request.method != "GET" and origin is not None:
            same_origin = _is_same_origin(origin, host)
            allowed_desktop = origin in _TAURI_ORIGINS
            valid_bearer = _has_valid_bearer(request)
            if not same_origin and not allowed_desktop and not (allow_remote and valid_bearer):
                resp = _finite_response(
                    _error("refused", f"a {request.method} from another origin ({origin}) is refused"),
                    status_code=403,
                )
                return _add_security_headers(resp, origin)

        # First visit token exchange: GET /?token=<token> -> Set-Cookie + 303 /
        if (
            request.method == "GET"
            and request.url.path == "/"
            and request.query_params.get("token")
            and _matches(request.query_params.get("token", ""))
        ):
            resp = RedirectResponse(url="/", status_code=303)
            resp.headers["Set-Cookie"] = _make_cookie(cookie_name, server_token)
            return _add_security_headers(resp, origin)

        if not _authorized(request):
            is_page = request.method == "GET" and not request.url.path.startswith("/v0/")
            has_cookie = (
                not _is_cross_origin(request)
                and bool(_parse_cookies(request.headers.get("cookie", ""), cookie_name))
            )
            reason = unauthorized(
                app.state.open_file,
                app.state.info_file,
                browser=is_page or has_cookie,
            )
            resp = _finite_response(_error("unauthorized", reason), status_code=401)
            resp.headers["WWW-Authenticate"] = "Bearer"
            return _add_security_headers(resp, origin)

        try:
            response = await call_next(request)
        except NotFinished as exc:
            response = _finite_response(_error("refused", str(exc)), status_code=409)
        except _PayloadTooLarge as exc:
            response = _finite_response(_error("refused", str(exc)), status_code=413)
        except ActuatorRefusal as exc:
            ref = refusal_record(exc) if (exc.code or exc.remedies or exc.facts) else None
            response = _finite_response(_error("refused", str(exc), refusal=ref), status_code=400)
        except _NotFound as exc:
            response = _finite_response(_error("not_found", str(exc)), status_code=404)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            response = _finite_response(
                _error("defect", f"{type(exc).__name__}: {exc}"),
                status_code=500,
            )
        return _add_security_headers(response, origin)

    @app.exception_handler(NotFinished)
    async def _handle_not_finished(_req: Request, exc: NotFinished) -> Response:
        return _finite_response(_error("refused", str(exc)), status_code=409)

    @app.exception_handler(_PayloadTooLarge)
    async def _handle_too_large(_req: Request, exc: _PayloadTooLarge) -> Response:
        return _finite_response(_error("refused", str(exc)), status_code=413)

    @app.exception_handler(ActuatorRefusal)
    async def _handle_refusal(_req: Request, exc: ActuatorRefusal) -> Response:
        ref = refusal_record(exc) if (exc.code or exc.remedies or exc.facts) else None
        return _finite_response(_error("refused", str(exc), refusal=ref), status_code=400)

    @app.exception_handler(_NotFound)
    async def _handle_not_found(_req: Request, exc: _NotFound) -> Response:
        return _finite_response(_error("not_found", str(exc)), status_code=404)

    async def _json_object(request: Request) -> dict[str, Any]:
        raw = await request.body()
        if not raw:
            return {}
        try:
            body = json.loads(raw)
        except ValueError as exc:
            raise ActuatorRefusal(f"the request body is not JSON: {exc}") from None
        if not isinstance(body, dict):
            raise ActuatorRefusal(
                "the request body is JSON but not an object; send this route's keys in one JSON object"
            )
        return body

    def _require_job(job_id: str) -> dict[str, Any]:
        summary = store.get(job_id)
        if summary is None:
            raise _NotFound(f"no job {job_id}")
        return summary

    # ------------------------------------------------------------------ core / version / doctor
    @app.get("/v0/version", tags=["System"], response_model=None)
    async def get_version():
        ver = "0.2.1"
        for dist_name in ("actuator-train", "actuator"):
            try:
                ver = importlib.metadata.version(dist_name)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
        return _finite_response(
            {
                "actuator": ver,
                "api": "v0",
                "documents": list(DOCUMENTS),
                "streaming": True,
                "features": [
                    "sse",
                    "multipart-uploads",
                    "adapter-toggle-compare",
                    "addons-installer",
                    "projects",
                ],
            }
        )

    @app.get("/v0/doctor", tags=["System"], response_model=None)
    async def get_doctor(refresh: bool = False):
        report = await asyncio.to_thread(doctor_cache.get, store.root, refresh=refresh)
        report["addons"] = addons.list_addons()
        report["quarantined_jobs"] = list(store.quarantined)
        return _finite_response(report)

    @app.post("/v0/validate", tags=["Recipes"], response_model=None)
    async def post_validate(request: Request):
        body = await _json_object(request)
        result = await asyncio.to_thread(_validate_in_process, body)
        return _finite_response(result)

    @app.get("/v0/recipes", tags=["Recipes"], response_model=None)
    async def get_recipes():
        from actuator.recipes.named import flag, listing

        listed = listing()
        for entry in listed["keys"]:
            entry["flag"] = flag(entry["key"])
        return _finite_response(listed)

    @app.post("/v0/train/preview", tags=["Recipes"], response_model=None)
    async def post_train_preview(request: Request):
        body = await _json_object(request)
        result = await asyncio.to_thread(_train_preview_in_process, body)
        return _finite_response(result)

    # ------------------------------------------------------------------ projects
    @app.get("/v0/projects", tags=["Projects"], response_model=None)
    async def get_projects():
        return _finite_response({"projects": _shown_projects(store)})

    @app.post("/v0/projects/rename", tags=["Projects"], response_model=None)
    async def post_rename_project(request: Request):
        body = await _json_object(request)
        renamed = store.rename_project(body.get("name"), body.get("to"))
        if renamed is None:
            raise _NotFound(f"no project {body.get('name')!r}")
        return _finite_response(renamed)

    # ------------------------------------------------------------------ jobs CRUD & snapshots
    @app.get("/v0/jobs", tags=["Jobs"], response_model=None)
    async def get_jobs(project: str | None = None):
        return _finite_response(
            {
                "jobs": [_shown_job(job) for job in store.jobs(project=project)],
                "quarantined": list(store.quarantined),
            }
        )

    @app.post("/v0/jobs", tags=["Jobs"], status_code=201, response_model=None)
    async def post_jobs(request: Request):
        body = await _json_object(request)
        created = store.create(body)
        return _finite_response(_shown_job(created), status_code=201)

    @app.get("/v0/jobs/{job_id}", tags=["Jobs"], response_model=None)
    async def get_job(job_id: str):
        return _finite_response(_shown_job(_require_job(job_id)))

    @app.delete("/v0/jobs/{job_id}", tags=["Jobs"], status_code=204, response_class=Response)
    async def delete_job(job_id: str) -> None:
        if not store.remove(job_id):
            raise _NotFound(f"no job {job_id}")

    @app.post("/v0/jobs/{job_id}/cancel", tags=["Jobs"], response_model=None)
    async def post_cancel_job(job_id: str):
        _require_job(job_id)
        updated = await asyncio.to_thread(store.cancel, job_id)
        return _finite_response(_shown_job(updated, job_id))

    @app.post("/v0/jobs/{job_id}/stop", tags=["Jobs"], response_model=None)
    async def post_stop_job(job_id: str):
        _require_job(job_id)
        updated = await asyncio.to_thread(store.stop, job_id)
        return _finite_response(_shown_job(updated, job_id))

    @app.get("/v0/jobs/{job_id}/log", tags=["Jobs"], response_model=None)
    async def get_job_log(job_id: str, after: str | None = None):
        job = _require_job(job_id)
        return _finite_response(_log(job, store.log_path(job_id), _after(after)))

    @app.get("/v0/jobs/{job_id}/events", tags=["Jobs"], response_model=None)
    async def get_job_events(job_id: str, after: str | None = None):
        job = _require_job(job_id)
        return _finite_response(_events(Path(job["report"]), _after(after)))

    @app.get("/v0/jobs/{job_id}/metrics", tags=["Jobs"], response_model=None)
    async def get_job_metrics(job_id: str, after: str | None = None):
        job = _require_job(job_id)
        return _finite_response(_rows(Path(job["report"]) / "metrics.jsonl", _after(after)))

    @app.get("/v0/jobs/{job_id}/phases", tags=["Jobs"], response_model=None)
    async def get_job_phases(job_id: str, after: str | None = None):
        job = _require_job(job_id)
        return _finite_response(_rows(Path(job["report"]) / "phases.jsonl", _after(after)))

    @app.get("/v0/jobs/{job_id}/completions", tags=["Jobs"], response_model=None)
    async def get_job_completions(job_id: str, after: str | None = None):
        job = _require_job(job_id)
        try:
            from actuator.cli.launch import COMPLETIONS_FILE
        except Exception:
            COMPLETIONS_FILE = "completions.jsonl"
        return _finite_response(_rows(Path(job["report"]) / COMPLETIONS_FILE, _after(after)))

    @app.get("/v0/jobs/{job_id}/documents", tags=["Jobs"], response_model=None)
    async def get_job_documents(job_id: str):
        job = _require_job(job_id)
        docs = await asyncio.to_thread(_documents, job, store.refusal_path(job_id))
        return _finite_response(docs)

    @app.get("/v0/jobs/{job_id}/explain", tags=["Jobs"], response_model=None)
    async def get_job_explain(job_id: str):
        job = _require_job(job_id)
        explained = await asyncio.to_thread(_explain_in_process, Path(job["report"]))
        return _finite_response(explained)

    # ------------------------------------------------------------------ real-time SSE streams
    @app.get("/v0/events", tags=["Streaming"], response_model=None)
    async def stream_global_events(request: Request):
        async def _gen() -> AsyncIterator[bytes]:
            sub = store.events.subscribe()
            stop_sub = shutdown_signal.subscribe()
            _, queue = sub
            _, stop_ev = stop_sub
            try:
                yield _sse_frame(
                    "connected",
                    {
                        "jobs": [_shown_job(j) for j in store.jobs()],
                        "projects": _shown_projects(store),
                        "quarantined": list(store.quarantined),
                    },
                )
                while not shutdown_signal.is_set:
                    if await request.is_disconnected():
                        break
                    get_task = asyncio.create_task(queue.get())
                    stop_task = asyncio.create_task(stop_ev.wait())
                    try:
                        done, pending = await asyncio.wait(
                            (get_task, stop_task),
                            timeout=15.0,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for task in pending:
                            task.cancel()
                            with suppress(asyncio.CancelledError):
                                await task
                        if not done:
                            yield b": keepalive\n\n"
                            continue
                        if stop_task in done:
                            break
                        msg = get_task.result()
                    except asyncio.CancelledError:
                        for task in (get_task, stop_task):
                            if not task.done():
                                task.cancel()
                        raise
                    if isinstance(msg.get("job"), dict):
                        msg = {**msg, "job": _shown_job(msg["job"])}
                    yield _sse_frame(msg["type"], msg)
            finally:
                store.events.unsubscribe(sub)
                shutdown_signal.unsubscribe(stop_sub)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/v0/jobs/{job_id}/stream", tags=["Streaming"], response_model=None)
    async def stream_job(job_id: str, request: Request, log_offset: int = 0):
        job = _require_job(job_id)
        report = Path(job["report"])
        log_path = store.log_path(job_id)
        metrics_path = report / "metrics.jsonl"
        phases_path = report / "phases.jsonl"
        completions_path = report / "completions.jsonl"

        async def _gen() -> AsyncIterator[bytes]:
            stop_sub = shutdown_signal.subscribe()
            _, stop_ev = stop_sub
            l_off = max(0, log_offset)
            m_off = 0
            p_off = 0
            c_off = 0
            l_buf = ""
            m_buf = ""
            p_buf = ""
            c_buf = ""
            last_status: tuple[Any, ...] | None = None
            t_start: float | None = None
            first_step: int | None = None

            def _drain_jsonl(buf: str, raw: bytes) -> tuple[str, list[dict[str, Any]]]:
                if not raw:
                    return buf, []
                combined = buf + raw.decode("utf-8", "replace")
                parts = combined.split("\n")
                rest = parts.pop()
                items = []
                for line in parts:
                    if not line.strip():
                        continue
                    with suppress(ValueError):
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            items.append(obj)
                return rest, items

            try:
                while not shutdown_signal.is_set:
                    if await request.is_disconnected():
                        break
                    cur = store.get(job_id)
                    if cur is None:
                        yield _sse_frame("deleted", {"id": job_id})
                        break
                    shown = _shown_job(cur)
                    sig = (
                        shown["status"],
                        shown["exit_code"],
                        shown["cancelled"],
                        shown.get("stop_requested"),
                        shown.get("outcome"),
                        shown.get("verified"),
                    )
                    if sig != last_status:
                        last_status = sig
                        yield _sse_frame("status", {"job": shown})

                    # Incremental byte-offset reads — O(delta) per tick
                    chunk, l_off = tail_file(log_path, l_off)
                    if chunk:
                        l_buf += chunk.decode("utf-8", "replace")
                        parts = l_buf.split("\n")
                        l_buf = parts.pop()
                        if parts:
                            cleaned = [line.rstrip("\r").rsplit("\r", 1)[-1] for line in parts]
                            yield _sse_frame("log", {"lines": cleaned, "offset": l_off})

                    m_chunk, m_off = tail_file(metrics_path, m_off)
                    m_buf, m_rows = _drain_jsonl(m_buf, m_chunk)
                    for row in m_rows:
                        step = row.get("step")
                        max_steps = row.get("max_steps") or row.get("total_steps")
                        eta_s = None
                        progress = None
                        if isinstance(step, (int, float)) and isinstance(max_steps, (int, float)) and max_steps > 0:
                            progress = min(1.0, max(0.0, float(step) / float(max_steps)))
                            now_t = time.monotonic()
                            if t_start is None:
                                t_start = now_t
                                first_step = int(step)
                            elif first_step is not None and step > first_step:
                                rate = (step - first_step) / max(0.001, now_t - t_start)
                                eta_s = max(0.0, (max_steps - step) / rate)
                        yield _sse_frame(
                            "metric",
                            {"row": row, "progress": progress, "eta_seconds": eta_s},
                        )

                    p_chunk, p_off = tail_file(phases_path, p_off)
                    p_buf, p_rows = _drain_jsonl(p_buf, p_chunk)
                    for row in p_rows:
                        yield _sse_frame("phase", {"row": row})

                    c_chunk, c_off = tail_file(completions_path, c_off)
                    c_buf, c_rows = _drain_jsonl(c_buf, c_chunk)
                    for row in c_rows:
                        yield _sse_frame("completion", {"row": row})

                    if shown["status"] == "finished":
                        # Flush any remaining trailing log text on completion.
                        if l_buf:
                            yield _sse_frame("log", {"lines": [l_buf], "offset": l_off})
                            l_buf = ""
                        yield _sse_frame("done", {"job": shown})
                        break

                    try:
                        await asyncio.wait_for(stop_ev.wait(), timeout=0.25)
                        break
                    except asyncio.TimeoutError:
                        continue
            finally:
                shutdown_signal.unsubscribe(stop_sub)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------ multipart binary uploads
    uploads_root = store.root / ".uploads"

    @app.post("/v0/uploads", tags=["Uploads"], status_code=201, response_model=None)
    async def post_upload(
        file: UploadFile = File(...),
        project: str | None = Form(default=None),
    ):
        safe_name = _sanitize_filename(file.filename)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in UPLOAD_EXTENSIONS:
            raise ActuatorRefusal(
                f"Unsupported file type {suffix or '(none)'!r}; accepted formats are "
                f"{sorted(UPLOAD_EXTENSIONS)}"
            )
        upload_id = str(uuid.uuid4())
        target_dir = uploads_root / upload_id
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / safe_name
        digest = hashlib.sha256()
        total = 0
        try:
            with open(dest, "wb") as out:
                while True:
                    chunk = await file.read(UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > upload_limit:
                        raise _PayloadTooLarge(
                            f"File exceeds the upload limit of {upload_limit} bytes."
                        )
                    digest.update(chunk)
                    out.write(chunk)
        except BaseException:
            shutil.rmtree(target_dir, ignore_errors=True)
            raise
        finally:
            await file.close()

        meta = {
            "id": upload_id,
            "filename": safe_name,
            "path": str(dest.resolve()),
            "size_bytes": total,
            "sha256": digest.hexdigest(),
            "content_type": file.content_type or mimetypes.guess_type(safe_name)[0] or "application/octet-stream",
            "kind": _upload_kind(suffix),
            "project": project,
        }
        (target_dir / ".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return _finite_response(meta, status_code=201)

    @app.get("/v0/uploads", tags=["Uploads"], response_model=None)
    async def get_uploads():
        items = []
        if uploads_root.is_dir():
            for meta_path in sorted(uploads_root.glob("*/.meta.json"), reverse=True):
                with suppress(OSError, ValueError):
                    items.append(json.loads(meta_path.read_text(encoding="utf-8")))
        return _finite_response({"uploads": items})

    @app.delete("/v0/uploads/{upload_id}", tags=["Uploads"], status_code=204, response_class=Response)
    async def delete_upload(upload_id: str) -> None:
        try:
            if str(uuid.UUID(upload_id)) != upload_id:
                raise _NotFound(f"no upload {upload_id}")
        except ValueError:
            raise _NotFound(f"no upload {upload_id}") from None
        target = uploads_root / upload_id
        if not target.is_dir():
            raise _NotFound(f"no upload {upload_id}")
        shutil.rmtree(target)

    # ------------------------------------------------------------------ models, hub, cache, data
    @app.get("/v0/models", tags=["Models"], response_model=None)
    async def get_models():
        from actuator.recipes import hardware

        models_path = Path(str(resources.files("actuator.ui") / "models.json"))
        catalog = json.loads(models_path.read_text(encoding="utf-8"))
        machine = hardware.detect()
        entry, reason = hardware.default_model(machine, None, processes=1)
        pick = (
            {"id": None, "revision": None}
            if entry is None
            else {"id": entry["id"], "revision": entry["revision"]}
        )
        return _finite_response(
            {
                **catalog,
                "device": machine.kind,
                "gpu_memory_gib": list(machine.gpu_memory_gib),
                "default": {**pick, "reason": reason},
            }
        )

    @app.get("/v0/models/memory", tags=["Models"], response_model=None)
    async def get_models_memory(id: str | None = None, revision: str | None = None):  # noqa: A002
        from actuator.recipes.memory import model_list

        if id:
            if not revision:
                raise ActuatorRefusal("give revision, the commit of id to estimate")
            return _finite_response({"models": model_list([{"id": id, "revision": revision}])})
        models_path = Path(str(resources.files("actuator.ui") / "models.json"))
        catalog = json.loads(models_path.read_text(encoding="utf-8"))["models"]
        return _finite_response({"models": model_list(catalog)})

    @app.get("/v0/local-models", tags=["Models"], response_model=None)
    async def get_local_models():
        detected = await asyncio.to_thread(detect_local_models)
        return _finite_response(detected)

    @app.get("/v0/export/types", tags=["Export"], response_model=None)
    async def get_export_types():
        from actuator.actuators.quantize import GGUF_DEFAULT, GGUF_NOTES, GGUF_TYPES

        types = [{"type": kind, "label": GGUF_NOTES.get(kind, "")} for kind in GGUF_TYPES]
        return _finite_response({"default": GGUF_DEFAULT, "gguf": types})

    @app.get("/v0/hub/models", tags=["Hub"], response_model=None)
    async def get_hub_models(search: str = "", filter: str | None = None):  # noqa: A002
        return _finite_response(await asyncio.to_thread(_hub_models, search, filter))

    @app.get("/v0/hub/datasets", tags=["Hub"], response_model=None)
    async def get_hub_datasets(search: str = ""):
        return _finite_response(await asyncio.to_thread(_hub_datasets, search))

    @app.get("/v0/hub/datasets/parts", tags=["Hub"], response_model=None)
    async def get_hub_dataset_parts(id: str = "", revision: str | None = None):  # noqa: A002
        return _finite_response(await asyncio.to_thread(_hub_dataset_parts, id, revision or None))

    @app.get("/v0/hub/token", tags=["Hub"], response_model=None)
    async def get_hub_token():
        return _finite_response(await asyncio.to_thread(_hub_token))

    @app.post("/v0/hub/token", tags=["Hub"], response_model=None)
    async def post_hub_token(request: Request):
        body = await _json_object(request)
        return _finite_response(await asyncio.to_thread(_hub_login, body.get("token")))

    @app.delete("/v0/hub/token", tags=["Hub"], status_code=204, response_class=Response)
    async def delete_hub_token() -> None:
        await asyncio.to_thread(_hub_logout)

    @app.get("/v0/cache", tags=["Cache"], response_model=None)
    async def get_cache():
        return _finite_response(await asyncio.to_thread(_cache, store.root))

    @app.post("/v0/cache/delete", tags=["Cache"], response_model=None)
    async def post_cache_delete(request: Request):
        body = await _json_object(request)
        model_id = body.get("id")
        if not isinstance(model_id, str) or not model_id:
            raise ActuatorRefusal("give id, the downloaded model to remove (owner/name)")

        def _do_delete() -> dict[str, Any]:
            hub = _hub()
            with store.admission_lock:
                if store.has_active_jobs():
                    raise ActuatorRefusal(
                        "Downloaded models are not removed while a job runs or waits to run."
                    )
                info = _hub_call(hub.scan_cache_dir)
                repos = [r for r in info.repos if r.repo_type == "model" and r.repo_id == model_id]
                if not repos:
                    raise ActuatorRefusal(f"{model_id} is not among the downloaded models.")
                revisions = [rev.commit_hash for repo in repos for rev in repo.revisions]
                chat.unload_locked()
                info.delete_revisions(*revisions).execute()
                return _cache(store.root)

        return _finite_response(await asyncio.to_thread(_do_delete))

    @app.post("/v0/data/preview", tags=["Data"], response_model=None)
    async def post_data_preview(request: Request):
        body = await _json_object(request)
        return _finite_response(await asyncio.to_thread(_data_preview, body))

    # ------------------------------------------------------------------ chat & compare chat
    def _resolve_chat_artifact(artifact: str | None, job_id: str | None) -> str:
        if artifact:
            return artifact
        if job_id:
            return store.door_model(job_id)
        raise ActuatorRefusal("give artifact (model directory) or job_id to chat with")

    @app.get("/v0/chat", tags=["Chat"], response_model=None)
    async def get_chat_info(artifact: str | None = None, job_id: str | None = None):
        resolved = _resolve_chat_artifact(artifact, job_id)
        info = await asyncio.to_thread(inspect_chat_artifact, resolved)
        info["warm"] = chat.warm_artifact == info["artifact"]
        return _finite_response(info)

    @app.post("/v0/chat/unload", tags=["Chat"], response_model=None)
    async def post_chat_unload():
        unloaded = await asyncio.to_thread(chat.unload)
        return _finite_response({"unloaded": unloaded})

    def _parse_chat_body(body: dict[str, Any]) -> dict[str, Any]:
        artifact = _resolve_chat_artifact(body.get("artifact"), body.get("job_id"))
        messages = body.get("messages")
        if not messages:
            raise ActuatorRefusal(
                "give messages, the conversation so far, oldest first, ending with the user's turn"
            )
        for flag_key in ("compare", "thinking"):
            if body.get(flag_key) not in (None, True, False):
                raise ActuatorRefusal(f"{flag_key} is true or false, not {body[flag_key]!r}")
        return {
            "artifact": artifact,
            "messages": messages,
            "compare": bool(body.get("compare")),
            "original_messages": body.get("original_messages"),
            "compare_model": body.get("compare_model"),
            "temperature": body.get("temperature"),
            "max_tokens": body.get("max_tokens"),
            "thinking": None if body.get("thinking") is None else bool(body["thinking"]),
        }

    @app.post("/v0/chat", tags=["Chat"], response_model=None)
    async def post_chat(request: Request):
        body = _parse_chat_body(await _json_object(request))
        result = await asyncio.to_thread(
            chat.reply,
            body["artifact"],
            body["messages"],
            compare=body["compare"],
            original_messages=body["original_messages"],
            compare_model=body["compare_model"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
            thinking=body["thinking"],
        )
        return _finite_response(result)

    def _iter_to_sse(
        iterator: Iterable[dict[str, Any]],
        *,
        cancel_event: threading.Event,
    ) -> AsyncIterator[bytes]:
        async def _async_gen() -> AsyncIterator[bytes]:
            loop = asyncio.get_running_loop()
            max_buffered = 256
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=max_buffered)
            cond = threading.Condition()
            in_flight = 0
            # Reserve 2 slots for a possible terminal error + end sentinel.
            item_capacity = max_buffered - 2

            def _safe_enqueue(entry: tuple[str, Any]) -> bool:
                if loop.is_closed():
                    return False

                def _put() -> None:
                    if queue.full():
                        with suppress(asyncio.QueueEmpty):
                            queue.get_nowait()
                    with suppress(asyncio.QueueFull):
                        queue.put_nowait(entry)

                try:
                    loop.call_soon_threadsafe(_put)
                    return True
                except RuntimeError:
                    return False

            def _produce() -> None:
                nonlocal in_flight
                try:
                    for item in iterator:
                        with cond:
                            while (
                                in_flight >= item_capacity
                                and not cancel_event.is_set()
                                and not loop.is_closed()
                            ):
                                cond.wait(timeout=0.1)
                            if cancel_event.is_set() or loop.is_closed():
                                break
                            in_flight += 1
                        if not _safe_enqueue(("item", item)):
                            break
                except ActuatorRefusal as exc:
                    if not cancel_event.is_set():
                        _safe_enqueue(
                            ("error", {"event": "error", "data": {"reason": str(exc)}})
                        )
                except Exception as exc:  # noqa: BLE001
                    if not cancel_event.is_set():
                        _safe_enqueue(
                            (
                                "error",
                                {"event": "error", "data": {"reason": plain_error(exc) or str(exc)}},
                            )
                        )
                finally:
                    close_fn = getattr(iterator, "close", None)
                    if callable(close_fn):
                        with suppress(Exception):
                            close_fn()
                    _safe_enqueue(("end", None))

            threading.Thread(target=_produce, daemon=True).start()
            stop_sub = shutdown_signal.subscribe()
            _, stop_ev = stop_sub
            try:
                while not shutdown_signal.is_set:
                    get_task = asyncio.create_task(queue.get())
                    stop_task = asyncio.create_task(stop_ev.wait())
                    try:
                        done, pending = await asyncio.wait(
                            (get_task, stop_task),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for task in pending:
                            task.cancel()
                            with suppress(asyncio.CancelledError):
                                await task
                        if stop_task in done:
                            break
                        kind, payload = get_task.result()
                    except asyncio.CancelledError:
                        for task in (get_task, stop_task):
                            if not task.done():
                                task.cancel()
                        raise
                    if kind == "item":
                        with cond:
                            in_flight = max(0, in_flight - 1)
                            cond.notify()
                    if kind == "end":
                        break
                    yield _sse_frame(payload["event"], payload["data"])
            finally:
                shutdown_signal.unsubscribe(stop_sub)
                cancel_event.set()
                with cond:
                    cond.notify_all()

        return _async_gen()

    @app.post("/v0/chat/stream", tags=["Chat"], response_model=None)
    async def post_chat_stream(request: Request):
        body = _parse_chat_body(await _json_object(request))
        # Validate upfront so bad artifacts/settings return HTTP 400 immediately.
        chat._validate_request(
            body["artifact"],
            body["messages"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
            thinking=body["thinking"],
        )
        cancel_event = threading.Event()
        stream = chat.stream_reply(
            body["artifact"],
            body["messages"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
            thinking=body["thinking"],
            cancel_event=cancel_event,
        )
        return StreamingResponse(
            _iter_to_sse(stream, cancel_event=cancel_event),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v0/chat/compare/stream", tags=["Chat"], response_model=None)
    async def post_chat_compare_stream(request: Request):
        body = _parse_chat_body(await _json_object(request))
        chat._validate_request(
            body["artifact"],
            body["messages"],
            compare=True,
            original_messages=body["original_messages"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
            thinking=body["thinking"],
        )
        cancel_event = threading.Event()
        stream = chat.stream_compare(
            body["artifact"],
            body["messages"],
            original_messages=body["original_messages"],
            compare_model=body["compare_model"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
            thinking=body["thinking"],
            cancel_event=cancel_event,
        )
        return StreamingResponse(
            _iter_to_sse(stream, cancel_event=cancel_event),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------ 1-click add-on installer
    @app.get("/v0/addons", tags=["Add-ons"], response_model=None)
    async def get_addons():
        return _finite_response({"addons": addons.list_addons()})

    @app.post("/v0/addons/{name}/install", tags=["Add-ons"], response_model=None)
    async def post_addon_install(name: str):
        return _finite_response(addons.start_install(name))

    @app.get("/v0/addons/{name}/stream", tags=["Add-ons"], response_model=None)
    async def stream_addon_install(name: str):
        addons.get_addon(name)  # validates name -> 400 if unknown

        async def _gen() -> AsyncIterator[bytes]:
            async for item in addons.stream_install(name, shutdown_signal=shutdown_signal):
                yield _sse_frame(item["event"], item["data"])

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------ static UI bundle
    @app.get("/", include_in_schema=False, response_model=None)
    async def serve_index():
        data, mime = _static_file("index.html")
        return Response(content=data, media_type=mime, headers={"Cache-Control": "no-cache"})

    @app.get("/static/{path:path}", include_in_schema=False, response_model=None)
    async def serve_static(path: str):
        data, mime = _static_file(path)
        cache = "public, max-age=31536000, immutable" if path.startswith("assets/") else "no-cache"
        return Response(content=data, media_type=mime, headers={"Cache-Control": cache})

    @app.get("/assets/{path:path}", include_in_schema=False, response_model=None)
    async def serve_assets(path: str):
        data, mime = _static_file(f"assets/{path}")
        return Response(
            content=data,
            media_type=mime,
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    return app


class JobAPIServer:
    """Uvicorn-backed HTTP server wrapping :func:`create_app` with pre-bound socket support.

    Preserves clean synchronous lifecycle controls (``server_address``, ``token``,
    ``serve_forever()``, ``shutdown()``, ``server_close()``) for both ``actuator serve``
    and tests binding port 0.
    """

    def __init__(
        self,
        address: tuple[str, int],
        store: JobStore,
        *,
        token: str | None = None,
        allow_remote: bool = False,
        chat_manager: ChatSessionManager | None = None,
        addon_manager: AddonManager | None = None,
    ) -> None:
        _, uvicorn = _require_server_deps()
        host, port = address
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            sock.listen(128)
        except OSError:
            sock.close()
            raise

        self._socket = sock
        self.server_address = sock.getsockname()[:2]
        self.token = token or secrets.token_urlsafe(32)
        self.cookie_name = f"actuator-token-{self.server_address[1]}"
        self.store = store
        self.allow_remote = allow_remote
        self.daemon_threads = True

        self.app = create_app(
            store,
            token=self.token,
            port=self.server_address[1],
            allow_remote=allow_remote,
            chat_manager=chat_manager,
            addon_manager=addon_manager,
        )
        config = uvicorn.Config(
            self.app,
            host=host,
            port=self.server_address[1],
            log_level="warning",
            access_log=False,
        )
        shutdown_signal = self.app.state.shutdown_signal

        class _ActuatorUvicornServer(uvicorn.Server):
            def install_signal_handlers(self) -> None:  # pragma: no cover - older uvicorn hook
                return None

            @contextlib.contextmanager
            def capture_signals(self):
                # Signal handling is owned by actuator.server.cli so SIGTERM/SIGINT/SIGHUP
                # trigger ShutdownSignal immediately and never re-raise after graceful cleanup.
                yield

            def handle_exit(self, sig: int, frame: Any) -> None:
                shutdown_signal.trigger()
                super().handle_exit(sig, frame)

            async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
                shutdown_signal.trigger()
                await super().shutdown(sockets=sockets)

        self._uvicorn = _ActuatorUvicornServer(config)
        self._started = threading.Event()
        self._done = threading.Event()

    @property
    def open_file(self) -> Path | None:
        return self.app.state.open_file

    @open_file.setter
    def open_file(self, value: Path | None) -> None:
        self.app.state.open_file = value

    @property
    def info_file(self) -> Path | None:
        return self.app.state.info_file

    @info_file.setter
    def info_file(self, value: Path | None) -> None:
        self.app.state.info_file = value

    def serve_forever(self) -> None:
        self._started.set()
        try:
            asyncio.run(self._uvicorn.serve(sockets=[self._socket]))
        finally:
            self.app.state.shutdown_signal.trigger()
            self._done.set()

    def shutdown(self) -> None:
        self.app.state.shutdown_signal.trigger()
        self._uvicorn.should_exit = True
        if self._started.is_set():
            self._done.wait(timeout=5.0)

    def server_close(self) -> None:
        self.app.state.shutdown_signal.trigger()
        self._uvicorn.should_exit = True
        if self._started.is_set():
            self._done.wait(timeout=2.0)
        with suppress(OSError):
            self._socket.close()
        self.app.state.chat.close()
