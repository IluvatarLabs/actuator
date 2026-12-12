"""Evolution Strategies (ES) training engine for Actuator.

Zero-Ray, zero-NCCL, precision-safe Evolution Strategies supporting full-parameter and LoRA
spaces across ``vllm``, ``torch``, and ``mlx`` rollout backends.

All ML libraries (``torch``, ``transformers``, ``vllm``, ``peft``, ``mlx``) are lazy-imported
inside runtime functions so importing :mod:`actuator.adapters.es` remains 0-torch.
"""

from __future__ import annotations

from actuator.adapters.es.perturbation import (
    MASTER_WEIGHT_MODES,
    NOISE_MODES,
    REWARD_SHAPING_MODES,
    TorchESWeightManager,
    derive_param_seed,
    fold_antithetic_updates,
    sample_iteration_tasks,
    shape_rewards,
    splitmix64,
    stochastic_round_to_dtype,
)
from actuator.adapters.es.trainer import (
    ESRunConfig,
    ESRunResult,
    run_es_recipe,
    train_es,
)
from actuator.adapters.es.workers import (
    ROLLOUT_BACKENDS,
    BaseRolloutWorker,
    ESWorkerPool,
    MLXRolloutWorker,
    TorchRolloutWorker,
    VLLMRolloutWorker,
    WorkerConfig,
    build_worker,
    resolve_rollout_backend,
)

__all__ = [
    "MASTER_WEIGHT_MODES",
    "NOISE_MODES",
    "REWARD_SHAPING_MODES",
    "ROLLOUT_BACKENDS",
    "BaseRolloutWorker",
    "ESRunConfig",
    "ESRunResult",
    "ESWorkerPool",
    "MLXRolloutWorker",
    "TorchESWeightManager",
    "TorchRolloutWorker",
    "VLLMRolloutWorker",
    "WorkerConfig",
    "build_worker",
    "derive_param_seed",
    "fold_antithetic_updates",
    "resolve_rollout_backend",
    "run_es_recipe",
    "sample_iteration_tasks",
    "shape_rewards",
    "splitmix64",
    "stochastic_round_to_dtype",
    "train_es",
]
