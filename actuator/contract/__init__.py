"""actuator.contract — the Actuator Host Contract (AHC v1).

**The only import surface a host sees.** This is load-bearing and CI-enforced:
hosts never import ``actuator.core``. Scripts that reach into controller internals
grow incompatible host conventions; the import wall makes that impossible.

The contract in one paragraph: a host declares its **capabilities** (which events
it emits, which verbs it can apply and how fast, which signals and knobs it
exposes); controllers declare their **requirements**; the kernel preflights the
match and refuses what cannot work. At each control point the host hands over a
serializable :class:`~actuator.contract.signals.SignalFrame`; the kernel decides
once, stages every write through a declared
:class:`~actuator.contract.knobs.KnobSpec` pipeline, broadcasts the staged
package, applies it at one barrier, and writes one
:class:`~actuator.contract.records.DecisionRecord` per controller per cycle. The
host owns the plant throughout — Actuator never calls ``optimizer.step``, ``save``
or ``load``.

Layout:

``events``      event taxonomy, cadence subscriptions, decimation, anti-chatter
``signals``     SignalFrame, signal registration, staleness, reduce modes
``knobs``       KnobSpec, phase-scoped authority, the write pipeline
``verbs``       the verb set with latency classes and after-events
``records``     DecisionRecord, append-only JSONL, the branch tree
``host``        HostAdapter, capabilities, preflight, ActuatorSession
``checkpoint``  controller state paired with plant state, rollback
``simhost``     SimulatedPlantHost — the reference host
``loader``      recipe -> assembled, preflighted control system

This package is stdlib-only. Torch enters with the TRL adapter
(``actuator.adapters``), behind this wall.
"""

from actuator.contract.checkpoint import (
    CheckpointManifest,
    CheckpointPairError,
    CheckpointStore,
    RequiredControllerMissing,
    rollback,
)
from actuator.contract.events import (
    AFTER_EVENTS,
    OPTIONAL_EVENTS,
    REQUIRED_EVENTS,
    AntiChatter,
    Cadence,
    CadenceGate,
    Event,
    EventBus,
    EventType,
    InputSpec,
    Subscription,
    SuppressionCause,
    TimeUnit,
    event_spec,
    ordering_violations,
)
from actuator.contract.host import (
    LADDER,
    ActuatorSession,
    ControllerBinding,
    ControlOutcome,
    DecisionPackage,
    HostAdapter,
    HostCapabilities,
    HostDriver,
    PreflightError,
    PreflightReport,
    RollbackPolicy,
    ShadowMode,
    StepBudgetMismatch,
    identity_broadcast,
    make_binding,
    preflight,
    reconcile_steps,
)
from actuator.contract.knobs import (
    ArbiterNotImplemented,
    KnobRegistry,
    KnobSpec,
    OwnershipError,
    WriteProvenance,
    WriterWindow,
)
from actuator.contract.loader import (
    Assembly,
    RecipeError,
    build,
    load_config,
    phase_boundaries,
    preflight_only,
)
from actuator.contract.qualify import (
    DEFAULT_MAX_P,
    DEFAULT_MIN_ABS_RHO,
    DEFAULT_MIN_N,
    Qualification,
    QualificationError,
    check_gate,
    validate_declared_qualification,
)
from actuator.contract.records import (
    AuditLog,
    BranchTree,
    DecisionRecord,
    JsonlWriter,
    RecordInput,
    tree_violations,
)
from actuator.contract.runscope import RUN_SCOPE, RunScope, RunStateJournal
from actuator.contract.signals import (
    SignalFrame,
    SignalMode,
    SignalRegistry,
    SignalSpec,
    SignalValue,
    frame_digest,
)
from actuator.contract.verbs import (
    VERB_SPECS,
    LatencyClass,
    Verb,
    VerbKind,
    VerbSpec,
    verb,
)

__version__ = "1"

__all__ = [
    "AFTER_EVENTS",
    "DEFAULT_MAX_P",
    "DEFAULT_MIN_ABS_RHO",
    "DEFAULT_MIN_N",
    "LADDER",
    "OPTIONAL_EVENTS",
    "REQUIRED_EVENTS",
    "RUN_SCOPE",
    "VERB_SPECS",
    "ActuatorSession",
    "AntiChatter",
    "ArbiterNotImplemented",
    "Assembly",
    "AuditLog",
    "BranchTree",
    "Cadence",
    "CadenceGate",
    "CheckpointManifest",
    "CheckpointPairError",
    "CheckpointStore",
    "ControlOutcome",
    "ControllerBinding",
    "DecisionPackage",
    "DecisionRecord",
    "Event",
    "EventBus",
    "EventType",
    "HostAdapter",
    "HostCapabilities",
    "HostDriver",
    "InputSpec",
    "JsonlWriter",
    "KnobRegistry",
    "KnobSpec",
    "LatencyClass",
    "OwnershipError",
    "PreflightError",
    "PreflightReport",
    "Qualification",
    "QualificationError",
    "RecipeError",
    "RecordInput",
    "RequiredControllerMissing",
    "RollbackPolicy",
    "RunScope",
    "RunStateJournal",
    "ShadowMode",
    "SignalFrame",
    "SignalMode",
    "SignalRegistry",
    "SignalSpec",
    "SignalValue",
    "StepBudgetMismatch",
    "Subscription",
    "SuppressionCause",
    "TimeUnit",
    "Verb",
    "VerbKind",
    "VerbSpec",
    "WriteProvenance",
    "WriterWindow",
    "build",
    "check_gate",
    "event_spec",
    "frame_digest",
    "identity_broadcast",
    "load_config",
    "make_binding",
    "ordering_violations",
    # Where each phase ends, answered by the phase machine itself, so a caller
    # never re-derives the boundary arithmetic.
    "phase_boundaries",
    "preflight",
    # `actuator validate` lints a recipe through this, from the package root.
    "preflight_only",
    "reconcile_steps",
    "rollback",
    "tree_violations",
    "validate_declared_qualification",
    "verb",
]
