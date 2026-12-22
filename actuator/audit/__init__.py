"""``actuator.audit`` — receipts, evidence bundles and the ship-gate.

Stdlib only, on purpose. A receipt is a JSON document, and reading one must not
require the stack that produced it: ``actuator explain`` works on a laptop with no
torch, which is also what lets a receipt be reviewed by someone who did not run
the job.
"""

from actuator.audit.acceptance_log import (
    ACCEPTANCE_LOG_ENV,
    ACCEPTANCE_LOG_SCHEMA,
    DEFAULT_ACCEPTANCE_LOG_FILENAME,
    AcceptanceEntry,
    append_acceptance_entry,
    default_acceptance_log_path,
    entry_from_receipt,
    entry_from_verdict,
    read_acceptance_log,
    record_shipgate_acceptance,
    summarize_acceptance_log,
)
from actuator.audit.evidence import Artifact, EvidenceBundle, bundle_for, digest_file
from actuator.audit.provenance import RunProvenance, capture_run_provenance, config_digest
from actuator.audit.receipt import (
    RECEIPT_SCHEMA,
    SetpointOutcome,
    build_receipt,
    outcome_for,
    read_receipt,
    render_receipt,
    write_receipt,
)
from actuator.audit.shipgate import GateCheck, GateVerdict, ship_gate

__all__ = [
    "ACCEPTANCE_LOG_ENV",
    "ACCEPTANCE_LOG_SCHEMA",
    "DEFAULT_ACCEPTANCE_LOG_FILENAME",
    "RECEIPT_SCHEMA",
    "AcceptanceEntry",
    "Artifact",
    "EvidenceBundle",
    "GateCheck",
    "GateVerdict",
    "RunProvenance",
    "SetpointOutcome",
    "append_acceptance_entry",
    "build_receipt",
    "bundle_for",
    "capture_run_provenance",
    "config_digest",
    "default_acceptance_log_path",
    "digest_file",
    "entry_from_receipt",
    "entry_from_verdict",
    "outcome_for",
    "read_acceptance_log",
    "read_receipt",
    "record_shipgate_acceptance",
    "render_receipt",
    "ship_gate",
    "summarize_acceptance_log",
    "write_receipt",
]
