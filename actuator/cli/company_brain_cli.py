"""``actuator company-brain {ingest|query|consolidate|revoke|status}`` CLI command.

Pure stdlib at import time so ``actuator --help`` and ``actuator company-brain --help``
never load PyTorch or transformers.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.company_brain.acl import BRAIN_MODES, CLASSIFICATIONS
from actuator.errors import ActuatorRefusal

__all__ = ["COMMAND", "HELP", "add_arguments", "run"]

COMMAND = "company-brain"
HELP = (
    "manage a two-layer company brain store (ingest, ACL-filtered query, consolidate, "
    "revoke, status)"
)


def _add_common(
    subparser: argparse.ArgumentParser, store_help: str = "company brain store directory"
) -> None:
    subparser.add_argument("--store", required=True, metavar="DIR", help=store_help)
    subparser.add_argument(
        "--json", dest="as_json", action="store_true", help="emit structured JSON output"
    )


def _add_ingest(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser(
        "ingest",
        help="ingest documents or JSONL/JSON records into an ACL-tagged company brain store",
    )
    p.add_argument(
        "source",
        metavar="SOURCE",
        help="local file (JSONL, JSON, Markdown, text) or directory of documents to ingest",
    )
    _add_common(p, "company brain store directory (created if missing)")
    p.add_argument(
        "--acl-scope",
        default=None,
        metavar="SCOPE",
        help=(
            "default ACL scope tag for records without one (e.g. org:public, team:finance, "
            "tenant:acme)"
        ),
    )
    p.add_argument(
        "--classification",
        default=None,
        choices=CLASSIFICATIONS,
        help="default document classification: volatile, restricted, workflow, or procedure",
    )
    p.add_argument(
        "--weight-eligible",
        action="store_const",
        const=True,
        default=None,
        help="explicitly mark ingested documents eligible for weight consolidation when permitted",
    )
    p.add_argument(
        "--no-scrub",
        action="store_true",
        help="disable automatic pre-write secret and credential redaction",
    )


def _add_query(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("query", help="run an ACL-pre-filtered query against a company brain store")
    p.add_argument("query", metavar="QUERY", help="question or search query text")
    _add_common(p)
    p.add_argument(
        "--principal",
        required=True,
        metavar="ID",
        help="authenticated principal identifier for ACL filtering",
    )
    p.add_argument(
        "--scopes",
        required=True,
        metavar="SCOPES",
        help="comma-separated ACL scopes granted to the principal (e.g. org:public,team:eng)",
    )
    p.add_argument(
        "--mode",
        default="brightendata",
        choices=BRAIN_MODES,
        help="routing mode: brightendata (safe ACL-filtered retrieval split)",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=5,
        metavar="INT",
        help="maximum number of ACL-filtered retrieval chunks to return (default: 5)",
    )


def _add_consolidate(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser(
        "consolidate",
        help="export cleared, weight-eligible records and consolidation manifest for training",
    )
    _add_common(p)
    p.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="output directory for consolidation_rows.jsonl and consolidation_manifest.json",
    )
    p.add_argument(
        "--mode",
        default="brightendata",
        choices=BRAIN_MODES,
        help="consolidation mode: brightendata (safe cleared workflow/procedure split)",
    )
    p.add_argument(
        "--target-acl-scope",
        "--acl-scope",
        dest="target_acl_scope",
        default="org:public",
        metavar="SCOPE",
        help="target ACL scope for consolidated training rows (default: org:public)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="preview eligible rows and excluded counts without writing files",
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="company_brain_command", required=True)
    _add_ingest(sub)
    _add_query(sub)
    _add_consolidate(sub)

    rev = sub.add_parser(
        "revoke",
        help=(
            "tombstone a document SHA in the store and flag affected consolidation runs for rebuild"
        ),
    )
    rev.add_argument("doc_sha", metavar="DOC_SHA", help="SHA-256 document digest to revoke")
    _add_common(rev)
    rev.add_argument(
        "--runs-dir",
        default=None,
        metavar="DIR",
        help="optional runs or consolidation directory to scan and mark affected manifests stale",
    )
    rev.add_argument(
        "--reason", default="", metavar="TEXT", help="audit reason for revoking this document"
    )

    st = sub.add_parser(
        "status",
        help="inspect document counts, ACL scopes, classifications, and revocations in a store",
    )
    _add_common(st)


def _to_payload(result: Any) -> dict[str, Any]:
    if isinstance(result, Mapping):
        return dict(result)
    to_dict = getattr(result, "to_dict", None)
    if callable(to_dict):
        dumped = to_dict()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    return {"result": result}


def _format_plain(action: str, payload: Mapping[str, Any]) -> str:
    lines: list[str] = [f"Company Brain ({action})"]
    for key, val in payload.items():
        if isinstance(val, (dict, list)):
            rendered = json.dumps(val, ensure_ascii=False)
            if len(rendered) > 120:
                rendered = f"{len(val)} item(s)"
        else:
            rendered = str(val)
        lines.append(f"  {key}: {rendered}")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    from actuator.cli._main import EXIT_OK
    from actuator.company_brain import (
        CompanyBrainStore,
        company_brain_consolidate,
        company_brain_ingest,
        company_brain_query,
        company_brain_revoke,
    )

    action = str(getattr(args, "company_brain_command", "") or "").strip()
    try:
        if action == "ingest":
            raw_res = company_brain_ingest(
                args.store,
                args.source,
                acl_scope=args.acl_scope,
                classification=args.classification,
                weight_eligible=args.weight_eligible,
                scrub_secrets=not bool(args.no_scrub),
            )
        elif action == "query":
            scopes = [s.strip() for s in str(args.scopes or "").split(",") if s.strip()]
            if not scopes:
                raise ActuatorRefusal(
                    "--scopes must list at least one ACL scope (for example: org:public,team:eng)."
                )
            if args.top_k < 1:
                raise ActuatorRefusal(f"--top-k must be at least 1, got {args.top_k}.")
            raw_res = company_brain_query(
                args.store,
                args.query,
                principal_id=args.principal,
                allowed_scopes=scopes,
                mode=args.mode,
                top_k=args.top_k,
            )
        elif action == "consolidate":
            raw_res = company_brain_consolidate(
                args.store,
                args.out,
                mode=args.mode,
                target_acl_scope=args.target_acl_scope,
                dry_run=bool(args.dry_run),
            )
        elif action == "revoke":
            raw_res = company_brain_revoke(
                args.store, args.doc_sha, runs_dir=args.runs_dir, reason=args.reason or ""
            )
        elif action == "status":
            store_root = Path(args.store).expanduser().resolve()
            db_file = store_root / "brain.sqlite3"
            if not db_file.is_file():
                raise ActuatorRefusal(
                    f"Company brain store not found at {store_root} (expected {db_file}).",
                    code="store_not_found",
                    facts={"store_dir": str(store_root)},
                )
            store = CompanyBrainStore(store_root)
            try:
                raw_res = store.status()
            finally:
                store.close()
        else:
            raise ActuatorRefusal(f"Unknown company-brain subcommand: {action!r}")
    except ActuatorRefusal:
        raise
    except (ValueError, FileNotFoundError) as exc:
        raise ActuatorRefusal(str(exc)) from None

    payload = _to_payload(raw_res)
    if getattr(args, "as_json", False):
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(_format_plain(action, payload))
    return EXIT_OK
