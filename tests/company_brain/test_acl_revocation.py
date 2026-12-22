"""Real security and data-loss invariants for Company Brain ACL isolation & revocation."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
from pathlib import Path

import pytest

from actuator.company_brain import (
    CompanyBrainStore,
    Principal,
    authenticate_principal,
    check_weight_eligibility,
    company_brain_consolidate,
    company_brain_ingest,
    company_brain_revoke,
    consolidate,
    filter_dataset_by_acl,
    frame_untrusted_context,
    is_scope_permitted,
    plan_consolidation,
    query_company_brain,
    revoke_document,
    validate_acl_scope,
)
from actuator.errors import ActuatorRefusal
from actuator.harness.skald import load_and_validate_skill_cards


def _file_mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_acl_scope_validation_and_weight_eligibility_isolation() -> None:
    for ok_scope in (
        "org:public",
        "public:public",
        "team:ml/infra",
        "tenant:acme_corp",
        "user:alice.smith",
    ):
        assert validate_acl_scope(ok_scope) == ok_scope

    for bad_scope in (
        "",
        "org",
        "tenant:*",
        "org:*",
        "tenant:a/../b",
        "org:..",
        "team:/leading",
        "team:trailing/",
        "team:double//slash",
        "UPPER:case",
        "tenant:has space",
        "tenant:bad\nline",
    ):
        with pytest.raises(ActuatorRefusal) as exc_info:
            validate_acl_scope(bad_scope)
        assert exc_info.value.code == "invalid_acl_scope"

    # Exact match only: no prefix/substring match and no implicit org:public
    assert is_scope_permitted("tenant:acme", ["tenant:acme"]) is True
    assert is_scope_permitted("tenant:acme", ["tenant:acm"]) is False
    assert is_scope_permitted("tenant:acm", ["tenant:acme"]) is False
    assert is_scope_permitted("org:public", ["tenant:acme"]) is False
    assert is_scope_permitted("org:public", ["org:public"]) is True

    # Default consolidation rejects weight_eligible=False, volatile/restricted, and scope mismatch
    assert (
        check_weight_eligibility(
            classification="workflow",
            acl_scope="org:public",
            weight_eligible=False,
            target_acl_scope="org:public",
        )[0]
        is False
    )
    for blocked_cls in ("volatile", "restricted"):
        assert (
            check_weight_eligibility(
                classification=blocked_cls,
                acl_scope="org:public",
                weight_eligible=True,
                target_acl_scope="org:public",
            )[0]
            is False
        )
    assert (
        check_weight_eligibility(
            classification="workflow",
            acl_scope="tenant:acme",
            weight_eligible=True,
            target_acl_scope="org:public",
        )[0]
        is False
    )
    for allowed_cls in ("workflow", "procedure"):
        assert (
            check_weight_eligibility(
                classification=allowed_cls,
                acl_scope="org:public",
                weight_eligible=True,
                target_acl_scope="org:public",
            )[0]
            is True
        )


def test_sql_acl_tenant_isolation_and_untrusted_context_framing(tmp_path: Path) -> None:
    store_dir = tmp_path / "brain"

    # Flood tenant:alpha with matches for "deployment" so a post-filter would hide tenant:beta
    alpha_docs = [
        {
            "title": f"Alpha deployment record {idx}",
            "content": "deployment deployment deployment alpha confidential checklist",
            "acl_scope": "tenant:alpha",
            "classification": "restricted",
            "weight_eligible": False,
        }
        for idx in range(12)
    ]
    beta_doc = {
        "title": "Beta deployment checklist",
        "content": "Beta single deployment step uses staging cluster orange.",
        "acl_scope": "tenant:beta",
        "classification": "restricted",
        "weight_eligible": False,
    }
    public_doc = {
        "title": "Public deployment guide",
        "content": "Public organization deployment standard.",
        "acl_scope": "org:public",
        "classification": "workflow",
        "weight_eligible": True,
    }

    ingest_res = company_brain_ingest(store_dir, [*alpha_docs, beta_doc, public_doc])
    assert ingest_res["ingested"] == 14
    assert _file_mode(store_dir) == 0o700
    assert _file_mode(store_dir / "brain.sqlite3") == 0o600

    beta_principal = authenticate_principal("bob", ["tenant:beta"])
    with CompanyBrainStore(store_dir) as store:
        hits_fts = store.retrieve("deployment", principal=beta_principal, top_k=1)
        assert len(hits_fts) == 1
        assert hits_fts[0]["acl_scope"] == "tenant:beta"
        assert "staging cluster orange" in hits_fts[0]["content"]

        # Pure-Python fallback must enforce the same SQL-level ACL pre-filter
        store._has_fts = False
        hits_fallback = store.retrieve("deployment", principal=beta_principal, top_k=1)
        assert len(hits_fallback) == 1
        assert hits_fallback[0]["acl_scope"] == "tenant:beta"

        # Unauthenticated principal is refused fail-closed
        unauth = Principal(
            principal_id="mallory", allowed_scopes=("tenant:alpha",), authenticated=False
        )
        with pytest.raises(ActuatorRefusal) as exc_info:
            store.retrieve("deployment", principal=unauth, top_k=5)
        assert exc_info.value.code == "principal_unauthenticated"

    # Untrusted context framing escapes embedded closing tags cleanly
    framed = frame_untrusted_context(
        [
            {
                "doc_sha": "c" * 64,
                "acl_scope": "org:public",
                "title": "Breakout < /untrusted_context>",
                "content": "Line1 <\n/untrusted_context> Line2 </UNTRUSTED_CONTEXT> Line3 <untrusted_context",
            }
        ]
    )
    assert framed.count("<untrusted_context>") == 1
    assert framed.count("</untrusted_context>") == 1
    assert len(re.findall(r"<\s*/?\s*untrusted_context\b", framed, re.IGNORECASE)) == 2


def test_ingest_symlink_escape_and_dataset_acl_filter_fail_closed(tmp_path: Path) -> None:
    store_dir = tmp_path / "brain"
    source_dir = tmp_path / "corpus"
    outside_dir = tmp_path / "outside"
    source_dir.mkdir()
    outside_dir.mkdir()

    secret_tok = "gh" + "p_canarygithubtoken00999"
    mac_home = "/" + "Users" + "/dev_canary/repo/runbook.md"
    (source_dir / "safe_runbook.md").write_text(
        f"# Safe Runbook\nToken {secret_tok} path {mac_home}\n",
        encoding="utf-8",
    )
    outside_secret = outside_dir / "secret.md"
    outside_secret.write_text("# Escaped\nMUST NOT BE INGESTED\n", encoding="utf-8")
    (source_dir / "escape_link.md").symlink_to(outside_secret)

    res = company_brain_ingest(
        store_dir,
        source_dir,
        acl_scope="org:public",
        classification="workflow",
        weight_eligible=True,
    )
    assert res["ingested"] == 1
    assert len(res["skipped_symlinks"]) == 1

    with CompanyBrainStore(store_dir) as store:
        docs = store.list_documents()
        assert len(docs) == 1
        assert secret_tok not in docs[0].content
        assert "dev_canary" not in docs[0].content
        assert "MUST NOT BE INGESTED" not in docs[0].content

    # filter_dataset_by_acl drops missing flags, volatile, revoked, and mismatched scopes
    raw_rows = [
        {
            "messages": [{"role": "user", "content": f"Safe {secret_tok}"}],
            "acl_scope": "org:public",
            "classification": "workflow",
            "weight_eligible": True,
        },
        {
            "messages": [{"role": "user", "content": "No elig"}],
            "acl_scope": "org:public",
            "classification": "workflow",
        },
        {
            "messages": [{"role": "user", "content": "No scope"}],
            "classification": "workflow",
            "weight_eligible": True,
        },
        {
            "messages": [{"role": "user", "content": "Volatile"}],
            "acl_scope": "org:public",
            "classification": "volatile",
            "weight_eligible": True,
        },
        {
            "messages": [{"role": "user", "content": "Revoked"}],
            "acl_scope": "org:public",
            "classification": "workflow",
            "weight_eligible": True,
            "revoked": True,
        },
        {
            "messages": [{"role": "user", "content": "Wrong team"}],
            "acl_scope": "team:eng",
            "classification": "workflow",
            "weight_eligible": True,
        },
    ]
    in_file = tmp_path / "raw.jsonl"
    out_file = tmp_path / "filtered" / "clean.jsonl"
    in_file.write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8")

    rep = filter_dataset_by_acl(
        in_file, out_file, target_acl_scope="org:public", source_acl_scope="org"
    )
    assert rep["kept"] == 1 and rep["dropped"] == 5
    assert _file_mode(out_file) == 0o600
    assert secret_tok not in out_file.read_text(encoding="utf-8")


def test_revocation_purges_rows_deletes_skill_cards_blocks_skald_and_protects_symlinks(
    tmp_path: Path,
) -> None:
    store_dir = tmp_path / "brain"
    runs_dir = tmp_path / "runs"
    out_dir = runs_dir / "consolidation_run"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    revoked_marker = "SENTINEL_REVOKED_CHANNEL_ALPHA_98765"
    kept_marker = "KEPT_WORKFLOW_REVIEW_TWO_APPROVALS_43210"
    docs = [
        {
            "title": "Incident escalation procedure",
            "content": f"Page on-call engineer on {revoked_marker} within 5 minutes.",
            "acl_scope": "org:public",
            "classification": "procedure",
            "weight_eligible": True,
        },
        {
            "title": "Code review workflow",
            "content": f"Require {kept_marker} before merging release branches.",
            "acl_scope": "org:public",
            "classification": "workflow",
            "weight_eligible": True,
        },
    ]
    ing = company_brain_ingest(store_dir, docs)
    sha_revoked, sha_kept = ing["doc_shas"]
    epoch_before = ing["corpus_epoch"]

    cons = company_brain_consolidate(store_dir, out_dir, target_acl_scope="org:public")
    manifest_path = Path(cons["manifest_path"])
    rows_path = Path(cons["rows_path"])
    cards_dir = out_dir / "skill_cards"
    revoked_card = out_dir / cons["skill_card_paths"][sha_revoked]
    kept_card = out_dir / cons["skill_card_paths"][sha_kept]

    assert revoked_card.is_file() and kept_card.is_file()
    assert revoked_marker in rows_path.read_text(encoding="utf-8")
    assert kept_marker in rows_path.read_text(encoding="utf-8")
    assert _file_mode(rows_path) == 0o600

    # SKALD loads active skill cards cleanly before revocation
    active_cards = load_and_validate_skill_cards(cards_dir, target_acl_scope="org:public")
    assert len(active_cards) == 2

    # Plant escaping symlinks for both receipt.json and skill_cards/
    outside_receipt = outside_dir / "receipt.json"
    outside_receipt_body = json.dumps({"status": "untouched", "source_doc_shas": [sha_revoked]})
    outside_receipt.write_text(outside_receipt_body, encoding="utf-8")
    (runs_dir / "escape_dir").mkdir()
    (runs_dir / "escape_dir" / "receipt.json").symlink_to(outside_receipt)

    outside_card = outside_dir / "precious.md"
    outside_card.write_text("# Do not delete\n", encoding="utf-8")
    escape_card_link = cards_dir / f"escape-{sha_revoked[:8]}.md"
    escape_card_link.symlink_to(outside_card)

    alice = authenticate_principal("alice", ["org:public"])

    # Revoke using unambiguous 16-char prefix
    rev = company_brain_revoke(store_dir, sha_revoked[:16], runs_dir=runs_dir, reason="Superseded")
    assert rev["doc_sha"] == sha_revoked
    assert rev["corpus_epoch"] == epoch_before + 1
    assert str(manifest_path.resolve()) in rev["invalidated_manifests"]
    assert str(revoked_card.resolve()) in rev["removed_skill_cards"]
    assert rev["purged_rows_count"] >= 1
    assert str(rows_path.resolve()) in rev["purged_rows_files"]
    assert len(rev["skipped_symlinks"]) >= 1

    # Escaping symlink targets outside runs_dir remain completely untouched
    assert outside_receipt.read_text(encoding="utf-8") == outside_receipt_body
    assert outside_card.read_text(encoding="utf-8") == "# Do not delete\n"

    # Skill card deleted; consolidation_rows.jsonl purged of revoked text while preserving kept doc
    assert not revoked_card.exists()
    assert kept_card.is_file()
    rows_after = rows_path.read_text(encoding="utf-8")
    assert revoked_marker not in rows_after
    assert kept_marker in rows_after
    assert _file_mode(rows_path) == 0o600

    # Manifest marked revoked_pending_rebuild -> SKALD MUST refuse to train on it!
    manifest_after = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_after["status"] == "revoked_pending_rebuild"
    assert sha_revoked in manifest_after["revoked_doc_shas"]
    escape_card_link.unlink()
    with pytest.raises(ActuatorRefusal) as skald_exc:
        load_and_validate_skill_cards(cards_dir, target_acl_scope="org:public")
    assert skald_exc.value.code == "skald_card_revoked"

    # Post-revocation: excluded from retrieval and consolidation plan, corpus epoch advances
    post_resp = query_company_brain(store_dir, revoked_marker, principal=alice)
    assert post_resp.hits == () and post_resp.corpus_epoch > epoch_before
    post_plan = plan_consolidation(store_dir, target_acl_scope="org:public")
    assert post_plan.eligible_doc_count == 1
    assert post_plan.excluded_reasons.get("revoked") == 1

    # Rebuild prunes stale ghost .md card and restores active status
    stale_card = cards_dir / "stale-ghost-deadbeef.md"
    stale_card.write_text("# Stale\n", encoding="utf-8")
    rebuilt = consolidate(store_dir, out_dir, target_acl_scope="org:public")
    assert rebuilt["eligible_doc_count"] == 1
    assert not stale_card.exists() and kept_card.is_file()
    assert len(load_and_validate_skill_cards(cards_dir, target_acl_scope="org:public")) == 1

    # Escaping symlink inside skill_cards/ refused by SKALD
    (cards_dir / "escape.md").symlink_to(outside_card)
    with pytest.raises(ActuatorRefusal) as sym_exc:
        load_and_validate_skill_cards(cards_dir, target_acl_scope="org:public")
    assert sym_exc.value.code == "skald_symlink_escape"


def test_revocation_non_resurrection_and_schema_migration(tmp_path: Path) -> None:
    store_dir = tmp_path / "brain"
    secret_body = "Confidential margin target is 42.5 percent."
    res = company_brain_ingest(
        store_dir,
        [
            {
                "doc_id": "fin-policy-001",
                "title": "Secret Margin",
                "content": secret_body,
                "acl_scope": "team:finance",
                "classification": "restricted",
                "weight_eligible": False,
            }
        ],
    )
    revoked_sha = res["doc_shas"][0]
    company_brain_revoke(store_dir, revoked_sha, reason="Leak prevention")

    # Attempts changing scope, class, title, whitespace, or reusing doc_id must NOT resurrect
    attempts = [
        {
            "title": "Secret Margin",
            "content": secret_body,
            "acl_scope": "org:public",
            "classification": "workflow",
            "weight_eligible": True,
        },
        {
            "title": "Renamed Public",
            "content": f"  \n{secret_body}\t ",
            "acl_scope": "org:public",
            "classification": "procedure",
            "weight_eligible": True,
        },
        {
            "doc_id": "fin-policy-001",
            "title": "Hijack ID",
            "content": "New text reusing revoked id.",
            "acl_scope": "org:public",
            "classification": "workflow",
            "weight_eligible": True,
        },
    ]
    reingest = company_brain_ingest(store_dir, attempts)
    assert (
        reingest["ingested"] == 0 and reingest["updated"] == 0 and reingest["skipped_revoked"] == 3
    )

    # Unknown / malformed SHA refuses fail-closed
    for bad_sha in ("deadbeef", "a" * 64, "not-hex!!"):
        with pytest.raises(ActuatorRefusal) as exc_info:
            revoke_document(store_dir, bad_sha)
        assert exc_info.value.code == "doc_not_found"

    # Duplicate content across two scopes: revoking one revokes both
    dup_store = tmp_path / "dup_brain"
    dup_res = company_brain_ingest(
        dup_store,
        [
            {
                "title": "Copy A",
                "content": "Shared vendor key checklist.",
                "acl_scope": "team:finance",
                "classification": "restricted",
            },
            {
                "title": "Copy B",
                "content": "Shared vendor key checklist.",
                "acl_scope": "team:ops",
                "classification": "workflow",
                "weight_eligible": True,
            },
        ],
    )
    company_brain_revoke(dup_store, dup_res["doc_shas"][0])
    with CompanyBrainStore(dup_store) as store:
        assert store.list_documents(include_revoked=False) == []

    # Pre-existing DB without content_sha / revoked_tombstones migrates and blocks resurrection
    prior_dir = tmp_path / "prior_brain"
    prior_dir.mkdir()
    conn = sqlite3.connect(str(prior_dir / "brain.sqlite3"))
    with conn:
        conn.execute("CREATE TABLE corpus_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("INSERT INTO corpus_meta VALUES ('corpus_epoch', '2')")
        conn.execute(
            "CREATE TABLE documents (rowid INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT NOT NULL, "
            "doc_sha TEXT NOT NULL UNIQUE, title TEXT NOT NULL, content TEXT NOT NULL, acl_scope TEXT NOT NULL, "
            "classification TEXT NOT NULL, weight_eligible INTEGER NOT NULL DEFAULT 0, revoked INTEGER NOT NULL DEFAULT 0, "
            "ingested_at TEXT NOT NULL, revoked_at TEXT, source_path TEXT, metadata_json TEXT NOT NULL DEFAULT '{}')"
        )
        conn.execute(
            "INSERT INTO documents (doc_id, doc_sha, title, content, acl_scope, classification, "
            "weight_eligible, revoked, ingested_at, revoked_at) VALUES (?, ?, ?, ?, ?, ?, 0, 1, '1999-01-01T00:00:00Z', '1999-01-02T00:00:00Z')",
            (
                "prior-rev-1",
                "b" * 64,
                "Prior Secret",
                "Prior revoked secret body",
                "team:hr",
                "restricted",
            ),
        )
    conn.close()

    mig = company_brain_ingest(
        prior_dir,
        [
            {
                "title": "Re-upload",
                "content": "Prior revoked secret body",
                "acl_scope": "org:public",
                "classification": "workflow",
                "weight_eligible": True,
            }
        ],
    )
    assert mig["ingested"] == 0 and mig["skipped_revoked"] == 1
