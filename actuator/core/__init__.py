"""actuator.core — the zero-dependency control kernel.

Stdlib only, by construction and by test (``tests/test_import_purity.py``):
no torch, no numpy, no pydantic ever enters this package. That boundary is what
lets the kernel test in milliseconds on CPU, run without an ML stack installed, and
drive non-torch plants.

Hosts do not import this package — everything crosses ``actuator.contract``.
"""

from actuator.core.budget import BudgetMismatchError, StepBudget, require_same_budget
from actuator.core.cascade import (
    CascadeConfig,
    CascadeNode,
    CascadeResult,
)
from actuator.core.config import CHANNEL_ACTIONS, ControllerConfig
from actuator.core.excite import PRBSExciter
from actuator.core.gates import (
    AUTHORIZE_MIN_K_SNR,
    DEFAULT_MIN_K_SNR,
    RETUNE_MIN_K_SNR,
    GateStatistic,
    GateTier,
    compute_gate_statistic,
    compute_K_snr,
    compute_K_snr_from_terms,
    compute_K_snr_normalized,
    passes_plant_id_gate,
)
from actuator.core.graph import (
    CascadeStage,
    ControllerGraph,
    Effect,
    ExciterStage,
    FeedforwardStage,
    GraphDecision,
    GuardrailStage,
    NonFinitePolicy,
    PIStage,
    SelectorStage,
    Stage,
    StageResult,
    TickContext,
    TunerStage,
    WiringError,
)
from actuator.core.guardrail import (
    AbsoluteThreshold,
    Action,
    ActionKind,
    BestSeenDelta,
    ConsecutiveOver,
    GuardrailConfig,
    GuardrailNode,
    GuardrailResult,
    GuardrailSample,
    GuardState,
    Latch,
    Predicate,
    PredicateVerdict,
    PreviousSampleDrop,
    PreviousSampleSpike,
    WindowDutyCycle,
    resolve_halt_reference,
)
from actuator.core.ident import (
    FOPDT_KEYS,
    PlantTransition,
    PredictionBacktest,
    RLSEstimator,
    RLSInitialization,
    replay_backtest,
)
from actuator.core.phases import BoundaryMode, Phase, PhaseSchedule
from actuator.core.pi import PIConfig, PINode, PIState, ResetScope
from actuator.core.rollback import (
    AmbiguousRollbackKeyError,
    RollbackDirection,
    RollbackPolicy,
    reject_ambiguous_rollback_keys,
)
from actuator.core.select import OverrideResult, OverrideSelectConfig, OverrideSelector
from actuator.core.setpoint import (
    ResolvedSetpoint,
    Setpoint,
    SetpointAlreadyResolvedError,
    SetpointResolutionError,
    coerce_resolved,
)
from actuator.core.tuning import SIMCTuner

__all__ = [
    "AUTHORIZE_MIN_K_SNR",
    "CHANNEL_ACTIONS",
    "DEFAULT_MIN_K_SNR",
    "FOPDT_KEYS",
    "RETUNE_MIN_K_SNR",
    "AbsoluteThreshold",
    "Action",
    "ActionKind",
    "AmbiguousRollbackKeyError",
    "BestSeenDelta",
    "BoundaryMode",
    "BudgetMismatchError",
    "CascadeConfig",
    "CascadeNode",
    "CascadeResult",
    "CascadeStage",
    "ConsecutiveOver",
    "ControllerConfig",
    "ControllerGraph",
    "Effect",
    "ExciterStage",
    "FeedforwardStage",
    "GateStatistic",
    "GateTier",
    "GraphDecision",
    "GuardState",
    "GuardrailConfig",
    "GuardrailNode",
    "GuardrailResult",
    "GuardrailSample",
    "GuardrailStage",
    "Latch",
    "NonFinitePolicy",
    "OverrideResult",
    "OverrideSelectConfig",
    "OverrideSelector",
    "PIConfig",
    "PINode",
    "PIStage",
    "PIState",
    "PRBSExciter",
    "Phase",
    "PhaseSchedule",
    "PlantTransition",
    "Predicate",
    "PredicateVerdict",
    "PredictionBacktest",
    "PreviousSampleDrop",
    "PreviousSampleSpike",
    "RLSEstimator",
    "RLSInitialization",
    "ResetScope",
    "ResolvedSetpoint",
    "RollbackDirection",
    "RollbackPolicy",
    "SIMCTuner",
    "SelectorStage",
    "Setpoint",
    "SetpointAlreadyResolvedError",
    "SetpointResolutionError",
    "Stage",
    "StageResult",
    "StepBudget",
    "TickContext",
    "TunerStage",
    "WindowDutyCycle",
    "WiringError",
    "coerce_resolved",
    "compute_K_snr",
    "compute_K_snr_from_terms",
    "compute_K_snr_normalized",
    "compute_gate_statistic",
    "passes_plant_id_gate",
    "reject_ambiguous_rollback_keys",
    "replay_backtest",
    "require_same_budget",
    "resolve_halt_reference",
]
