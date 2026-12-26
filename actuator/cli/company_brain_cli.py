"""``actuator company-brain {ingest|query|consolidate|revoke|status}`` CLI command."""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator import company_brain
from actuator.cli._render import show
from actuator.cli.declare import add_actions, arg, as_json, flag, given
from actuator.company_brain.acl import BRAIN_MODES, CLASSIFICATIONS
from actuator.errors import ActuatorRefusal

_STORE = flag("company brain store directory", metavar="DIR", required=True)
IngestFlags = {
    "source": arg(
        "local file (JSONL, JSON, Markdown, text) or directory of documents to ingest",
        metavar="SOURCE",
    ),
    "store": flag(
        "company brain store directory (created if missing)", metavar="DIR", required=True
    ),
    "as_json": as_json(),
    "acl_scope": flag(
        "default ACL scope tag for records without one (e.g. org:public, team:finance, tenant:acme)",
        metavar="SCOPE",
    ),
    "classification": flag(
        "default document classification: volatile, restricted, workflow, or procedure",
        choices=CLASSIFICATIONS,
    ),
    "weight_eligible": flag(
        "explicitly mark ingested documents eligible for weight consolidation when permitted",
        action="store_const",
        const=True,
    ),
    "no_scrub": flag("disable automatic pre-write secret and credential redaction", False),
}
QueryFlags = {
    "query": arg("question or search query text", metavar="QUERY"),
    "store": _STORE,
    "as_json": as_json(),
    "principal": flag(
        "authenticated principal identifier for ACL filtering", metavar="ID", required=True
    ),
    "scopes": flag(
        "comma-separated ACL scopes granted to the principal (e.g. org:public,team:eng)",
        metavar="SCOPES",
        required=True,
    ),
    "mode": flag(
        "routing mode: brightendata (safe ACL-filtered retrieval split)",
        "brightendata",
        choices=BRAIN_MODES,
    ),
    "top_k": flag(
        "maximum number of ACL-filtered retrieval chunks to return (default: 5)", 5, "INT"
    ),
}
ConsolidateFlags = {
    "store": _STORE,
    "as_json": as_json(),
    "out": flag(
        "output directory for consolidation_rows.jsonl and consolidation_manifest.json",
        metavar="DIR",
        required=True,
    ),
    "mode": flag(
        "consolidation mode: brightendata (safe cleared workflow/procedure split)",
        "brightendata",
        choices=BRAIN_MODES,
    ),
    "target_acl_scope": flag(
        "target ACL scope for consolidated training rows (default: org:public)",
        "org:public",
        "SCOPE",
        names=("--target-acl-scope", "--acl-scope"),
    ),
    "dry_run": flag("preview eligible rows and excluded counts without writing files", False),
}
RevokeFlags = {
    "doc_sha": arg("SHA-256 document digest to revoke", metavar="DOC_SHA"),
    "store": _STORE,
    "as_json": as_json(),
    "runs_dir": flag(
        "optional runs or consolidation directory to scan and mark affected manifests stale",
        metavar="DIR",
    ),
    "reason": flag("audit reason for revoking this document", "", "TEXT"),
}
StatusFlags = {"store": _STORE, "as_json": as_json()}

_ACTIONS = {
    "ingest": (
        "ingest documents or JSONL/JSON records into an ACL-tagged company brain store",
        IngestFlags,
    ),
    "query": ("run an ACL-pre-filtered query against a company brain store", QueryFlags),
    "consolidate": (
        "export cleared, weight-eligible records and consolidation manifest for training",
        ConsolidateFlags,
    ),
    "revoke": (
        "tombstone a document SHA in the store and flag affected consolidation runs for rebuild",
        RevokeFlags,
    ),
    "status": (
        "inspect document counts, ACL scopes, classifications, and revocations in a store",
        StatusFlags,
    ),
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_actions(parser, "company_brain_command", _ACTIONS)


def _act(command: str, store: str, asked: dict[str, Any]) -> Any:
    if command == "ingest":
        return company_brain.company_brain_ingest(
            store, asked.pop("source"), scrub_secrets=not asked.pop("no_scrub"), **asked
        )
    if command == "consolidate":
        return company_brain.company_brain_consolidate(store, asked.pop("out"), **asked)
    if command == "revoke":
        return company_brain.company_brain_revoke(store, asked.pop("doc_sha"), **asked)
    if command == "query":
        scopes = [s.strip() for s in asked.pop("scopes").split(",") if s.strip()]
        if asked["top_k"] < 1:
            raise ActuatorRefusal(f"--top-k must be at least 1, got {asked['top_k']}.")
        return company_brain.company_brain_query(
            store,
            asked.pop("query"),
            principal_id=asked.pop("principal"),
            allowed_scopes=scopes,
            **asked,
        )
    root = Path(store).expanduser().resolve()
    database = root / "brain.sqlite3"
    if not database.is_file():
        raise ActuatorRefusal(
            f"Company brain store not found at {root} (expected {database}).",
            code="store_not_found",
            facts={"store_dir": str(root)},
        )
    with contextlib.closing(company_brain.CompanyBrainStore(root)) as opened:
        return opened.status()


def run(args: argparse.Namespace) -> int:
    asked = given(args, _ACTIONS[args.company_brain_command][1])
    as_j = asked.pop("as_json")
    try:
        result = _act(args.company_brain_command, asked.pop("store"), asked)
    except (ValueError, FileNotFoundError) as exc:
        raise exc if isinstance(exc, ActuatorRefusal) else ActuatorRefusal(str(exc)) from None
    document = dict(result if isinstance(result, Mapping) else result.to_dict())
    if not as_j:
        print(f"Company Brain ({args.company_brain_command})")
    show(document, as_json=as_j)
    return 0
