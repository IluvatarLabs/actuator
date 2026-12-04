"""``actuator.audit`` — receipts, evidence bundles and the ship-gate.

Stdlib only, on purpose. A receipt is a JSON document, and reading one must not
require the stack that produced it: ``actuator explain`` works on a laptop with no
torch, which is also what lets a receipt be reviewed by someone who did not run
the job.
"""

from actuator.audit.evidence import Artifact, EvidenceBundle, bundle_for, digest_file
from actuator.audit.log import (
    AuditChainVerification,
    AuditReadResult,
    audit_log_parts,
    read_audit_log,
    verify_audit_chain,
)
from actuator.audit.provenance import RunProvenance, capture_run_provenance, config_digest
from actuator.audit.receipt import (
    RECEIPT_SCHEMA,
    SetpointOutcome,
    build_receipt,
    explain_run_dir,
    outcome_for,
    read_receipt,
    render_receipt,
    write_receipt,
)
from actuator.audit.shipgate import GateCheck, GateVerdict, ship_gate

__all__ = [
    "RECEIPT_SCHEMA",
    "Artifact",
    "AuditChainVerification",
    "AuditReadResult",
    "EvidenceBundle",
    "GateCheck",
    "GateVerdict",
    "RunProvenance",
    "SetpointOutcome",
    "audit_log_parts",
    "build_receipt",
    "bundle_for",
    "capture_run_provenance",
    "config_digest",
    "digest_file",
    "explain_run_dir",
    "outcome_for",
    "read_audit_log",
    "read_receipt",
    "render_receipt",
    "ship_gate",
    "verify_audit_chain",
    "write_receipt",
]
