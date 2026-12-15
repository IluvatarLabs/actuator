"""Two-Layer Company Brain runtime: ACL-pre-filtered retrieval, safe consolidation, and revocation.

Pure Apache-2.0 standard-library core with zero PyTorch imports at import time.
Implements:
- Default ``brightendata`` split: volatile, restricted, and tenant-scoped facts stay
  strictly in the ACL-pre-filtered SQLite retrieval store; only explicitly cleared
  ``weight_eligible=True`` ``workflow``/``procedure`` documents matching ``target_acl_scope``
  consolidate into skill cards and training rows.
- Opt-in ``vtr`` (Route-to-Remember) mode: factual consolidation guarded by upfront
  ~100M-token write-cost accounting, authenticated per-principal ACL pre-filtering,
  isolated per-principal KV prefix cache keys, untrusted-context framing with tools
  disabled on fallback, Verify-Then-Regenerate verification, and ``revoke(doc_sha)``
  artifact invalidation and rebuild scheduling.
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
    VTR_DEFAULT_WRITE_COST_TOKENS,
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
    compute_kv_prefix_key,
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
    "VTR_DEFAULT_WRITE_COST_TOKENS",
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
    "compute_kv_prefix_key",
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
    """Ingest files, directories, or document mappings into a Company Brain store."""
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
    model: str = "",
    secret_key: str | None = None,
    signature: str | None = None,
    require_signature: bool = False,
    generator_fn: Callable[[str, bool], str] | None = None,
    verifier_fn: Callable[[str, str, Sequence[Mapping[str, Any]]], bool] | None = None,
) -> QueryResponse:
    """Authenticate a principal and query the Company Brain store."""
    principal = authenticate_principal(
        principal_id,
        allowed_scopes,
        secret_key=secret_key,
        signature=signature,
        require_signature=require_signature,
    )
    return query_company_brain(
        store_dir,
        query,
        principal=principal,
        mode=mode,
        top_k=top_k,
        model=model,
        generator_fn=generator_fn,
        verifier_fn=verifier_fn,
    )


def company_brain_consolidate(
    store_dir: str | Path,
    out_dir: str | Path,
    *,
    mode: str = "brightendata",
    target_acl_scope: str = DEFAULT_TARGET_ACL_SCOPE,
    dry_run: bool = False,
    write_cost_tokens: int | None = None,
) -> dict[str, Any]:
    """Plan or execute Company Brain consolidation into training rows and skill cards."""
    return consolidate(
        store_dir,
        out_dir,
        mode=mode,
        target_acl_scope=target_acl_scope,
        dry_run=dry_run,
        write_cost_tokens=write_cost_tokens,
    )


def company_brain_revoke(
    store_dir: str | Path,
    doc_sha: str,
    *,
    runs_dir: str | Path | None = None,
    reason: str = "",
) -> dict[str, Any]:
    """Revoke a document by SHA-256 (or unique prefix), invalidating downstream artifacts."""
    return revoke_document(
        store_dir,
        doc_sha,
        runs_dir=runs_dir,
        reason=reason,
    )
