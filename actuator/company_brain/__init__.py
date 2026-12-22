"""Two-Layer Company Brain runtime: ACL-pre-filtered retrieval, safe consolidation, and revocation.

Pure Apache-2.0 stdlib core (with lazy optional PDF/DOCX extraction and zero PyTorch imports
at import time). Implements the ``brightendata`` safe split: volatile, restricted, and
tenant-scoped facts stay strictly in the ACL-pre-filtered SQLite retrieval store, while only
explicitly cleared ``weight_eligible=True`` ``workflow``/``procedure`` documents matching
``target_acl_scope`` consolidate into skill cards and training rows.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.company_brain.acl import (
    BRAIN_MODES,
    CLASSIFICATIONS,
    COMPANY_BRAIN_SCHEMA,
    DEFAULT_TARGET_ACL_SCOPE,
    Principal,
    authenticate_principal,
    check_weight_eligibility,
    filter_dataset_by_acl,
    is_scope_permitted,
    validate_acl_scope,
    validate_classification,
    validate_mode,
)
from actuator.company_brain.revoke import revoke_document
from actuator.company_brain.router import (
    ConsolidationPlan,
    QueryResponse,
    consolidate,
    frame_untrusted_context,
    plan_consolidation,
    query_company_brain,
)
from actuator.company_brain.store import BrainDocument, CompanyBrainStore

__all__ = [
    "BRAIN_MODES",
    "CLASSIFICATIONS",
    "COMPANY_BRAIN_SCHEMA",
    "DEFAULT_TARGET_ACL_SCOPE",
    "BrainDocument",
    "CompanyBrainStore",
    "ConsolidationPlan",
    "Principal",
    "QueryResponse",
    "authenticate_principal",
    "check_weight_eligibility",
    "company_brain_consolidate",
    "company_brain_ingest",
    "company_brain_query",
    "company_brain_revoke",
    "consolidate",
    "filter_dataset_by_acl",
    "frame_untrusted_context",
    "is_scope_permitted",
    "plan_consolidation",
    "query_company_brain",
    "revoke_document",
    "validate_acl_scope",
    "validate_classification",
    "validate_mode",
]


def company_brain_ingest(
    store_dir: str | Path,
    source: str | Path | Sequence[Mapping[str, Any]],
    *,
    acl_scope: str | None = None,
    classification: str | None = None,
    weight_eligible: bool | None = None,
    scrub_secrets: bool = True,
) -> dict[str, Any]:
    """Ingest files (JSONL/JSON/MD/TXT/DOCX/PDF), directories, or mappings into a Company Brain store."""
    with CompanyBrainStore(store_dir) as store:
        return store.ingest_documents(
            source,
            acl_scope=acl_scope,
            classification=classification,
            weight_eligible=weight_eligible,
            scrub_secrets=scrub_secrets,
        )


def company_brain_query(
    store_dir: str | Path,
    query: str,
    *,
    principal_id: str,
    allowed_scopes: Sequence[str],
    mode: str = "brightendata",
    top_k: int = 5,
    generator_fn: Callable[[str, bool], str] | None = None,
) -> QueryResponse:
    """Validate a principal and run an ACL-pre-filtered SQLite query."""
    return query_company_brain(
        store_dir,
        query,
        principal=authenticate_principal(principal_id, allowed_scopes),
        mode=mode,
        top_k=top_k,
        generator_fn=generator_fn,
    )


def company_brain_consolidate(
    store_dir: str | Path,
    out_dir: str | Path,
    *,
    mode: str = "brightendata",
    target_acl_scope: str = DEFAULT_TARGET_ACL_SCOPE,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Plan or execute Company Brain consolidation into training rows and skill cards."""
    return consolidate(
        store_dir, out_dir, mode=mode, target_acl_scope=target_acl_scope, dry_run=dry_run
    )


def company_brain_revoke(
    store_dir: str | Path, doc_sha: str, *, runs_dir: str | Path | None = None, reason: str = ""
) -> dict[str, Any]:
    """Revoke a document by SHA-256 (or unique prefix), purging rows and invalidating manifests."""
    return revoke_document(store_dir, doc_sha, runs_dir=runs_dir, reason=reason)
