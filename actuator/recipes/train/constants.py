"""Constants and pure helpers shared across ``actuator.recipes.train``."""

from __future__ import annotations

import math
from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from typing import Any

from actuator.data.cli import SPLIT_DEFAULTS
from actuator.data.rows import GOAL_KINDS
from actuator.errors import ActuatorRefusal
from actuator.eval.spec import HELDOUT
from actuator.recipes import named
from actuator.recipes.optimizers import is_custom_optimizer
from actuator.recipes.pipeline import looks_like_local_dataset_path
from actuator.recipes.schema import (
    DENSE_UNSCALED_MODEL_TYPES,
    FAST_PATH_PARTS,
    MLX_HARD_UNSUPPORTED,
    TOGGLE_KINDS,
    hub_source,
    is_gguf_source,
    offload_layers_active,
    rollout_kv_cache_mode,
    vllm_weight_sharing_active,
)

Note = tuple[str, str]

_SELF_DISTILL_ALIASES = frozenset({"self-distill", "self_distill", "sdft", "opsd"})
_GOAL_MAP = {
    **GOAL_KINDS,
    "sdpo": "sdpo",
    "mopd": "mopd",
    "simpo": "simpo",
    "circuit-breaker": "circuit_breaker",
    "embed": "embed",
    "rerank": "rerank",
    "decision": "decision",
    "classifier": "decision",
    "router": "router",
}
GOALS = tuple(
    dict.fromkeys(
        (
            "auto",
            *GOAL_KINDS,
            "sdpo",
            "mopd",
            "simpo",
            "circuit-breaker",
            "embed",
            "rerank",
            "decision",
            "classifier",
            "router",
            "self-distill",
            "sdft",
            "opsd",
        )
    )
)
_CIRCUIT_BREAKER_STEPS = 80
_CIRCUIT_BREAKER_STEPS_WHY = "80 optimizer steps for LoRA Circuit Breaker representation rerouting"
_AUTO = {
    "preference": "dpo",
    "unpaired-preference": "kto",
    "prompt-only": "grpo",
    "tasks": "grpo",
    "retrieval-pairs": "embed",
    "scored-pairs": "rerank",
    "decision": "decision",
    "router-traces": "router",
}
_RULE = (
    "a reward -> RL (GRPO), preference pairs -> DPO, unpaired labels -> KTO, otherwise SFT; "
    "when in doubt, SFT"
)
DEFAULT_EVAL = HELDOUT
RECIPE_FILENAME = "recipe.yaml"
EXAMPLE = "example:"

_ALWAYS: dict[str, tuple[Any, str]] = {
    "run.seed": (0, "default random seed"),
    "transform.backend": ("trl", "local trainer backend"),
    "control": (
        {"safety": {"interlock": True}},
        "guards against non-finite gradients with zero overhead",
    ),
    "compute": ("local", "run on this machine"),
}
_DISTILL_TEMPERATURE = 2.0
_DISTILL_WEIGHT = 0.25
_ON_POLICY_TEMPERATURE = 1.0
_ON_POLICY_SHAPES = ("prompt-only", "prompt-completion")
_ACTUATOR_WHY = (
    f"Actuator fast-path engine on CUDA ({', '.join(FAST_PATH_PARTS)}); override with "
    "--engine trl or --engine unsloth"
)
_PADDING_FREE_WHY = (
    "joins micro-batch examples without padding tokens while keeping training.max_length"
)
_SFT_LIGER_WHY = "enables Liger rotary/norm kernels on CUDA where supported"
_VISION_REFUSED = {
    "training.packing": "packing",
    "training.padding_free": "padding-free batching",
    "training.assistant_only_loss": "assistant-only loss",
}
_VISION_WHY = "TRL's vision path does not support {} on multimodal rows"
_GRPO_VLLM_WHY = "sized with vLLM generation beside training for faster GRPO rollouts"
_ASYNC_WHY = "async vLLM server on GPU 2 overlaps rollout generation with training on GPU 1"
_CHUNKED_LOGPS_WHY = {
    "dpo": "chunked DPO log-probabilities avoid materializing full-vocabulary logits",
    "grpo": "chunked GRPO log-probabilities avoid materializing full-vocabulary logits",
}
_TRL_PASSES = {"grpo": 3}
_PREFERENCE_KINDS = frozenset({"dpo", "orpo", "simpo", "kto"})
_PREFERENCE_BEST_PASSES = 2
_TRL_PASSES_WHY = "3 passes for {kind} (standard GRPO budget)"
_TASK_SET_STEPS = 50
_TASK_SET_STEPS_WHY = "50 optimizer steps for interactive RL environment episodes"
_HARNESS_CONTEXT_LARGE = 16384
_HARNESS_CONTEXT_SMALL = 8192
_HARNESS_LARGE_CARD_GIB = 20.0
_COOPT_MODES = ("off", "alternating")
_HARNESS_OPT_ENGINES = ("gepa", "skillopt")
_TASK_SET_PLAY: dict[str, tuple[Any, str]] = {
    "training.max_length": (2048, "room for multi-turn tool calls and answers"),
    "training.enable_thinking": (False, "direct tool-calling turns without hidden reasoning"),
    "trainer_args.max_tool_calling_iterations": (25, "bounded agent tool iterations per episode"),
}
_TASK_SET_PLAY_WHY = "environment rollout default ({source})"
_MLX_WHY = "native Apple Silicon MLX training and evaluation"
FULL_FINETUNING_WHY = (
    "--full-finetuning trains all model weights with no LoRA adapter or 4-bit base"
)
_FULL_LORA_ENGINES = ("unsloth", "mlx")
_OFF_MLX = "trains with TRL instead of MLX because "
_OFF_MLX_PLAIN = (
    "This run trains with the general engine instead of the Mac engine, which cannot train "
    "it as it is set up."
)
_MANAGED_ENV_PREFIXES = ("env:", "vf:", "openenv:")
_PLAIN_SHAPE = {
    "text": "plain text",
    "messages": "conversations",
    "prompt-completion": "prompts with answers",
    "preference": "preference pairs (a prompt with a better and a worse answer)",
    "unpaired-preference": "answers labelled good or bad",
    "prompt-only": "prompts without answers",
    "tasks": "tasks played in containers (a container task set)",
    "retrieval-pairs": "search queries with matching passages",
    "scored-pairs": "query-document pairs with relevance scores",
    "decision": "structured decision examples (state + expected_output)",
    "router-traces": "multi-model routing traces or score matrices",
}
_PLAIN_GOAL = {
    "sft": "learning from examples",
    "preference": "learning from preference pairs",
    "simpo": "learning from preference pairs without a reference model",
    "distill": "learning from a teacher model",
    "self-distill": "learning from hints in your examples",
    "sdpo": "on-policy self-distillation with feedback or rewards",
    "mopd": "async multi-server on-policy distillation (2+ CUDA GPUs)",
    "reward": "learning to score answers (a reward model)",
    "embed": "learning text embeddings (search & retrieval)",
    "rerank": "learning to rerank search results",
    "decision": "calibrated decision / classification heads on a frozen model",
    "classifier": "calibrated decision / classification heads on a frozen model",
    "router": "cost-quality model router on a frozen model",
    "circuit-breaker": "hardening safety guardrails (circuit breaker)",
}
GOAL_WORDS = {"auto": "chosen from your examples", **_PLAIN_GOAL}
GOAL_LABELS = dict(GOAL_WORDS)
_REWARD_FORMS = (
    "a probe pack that scores them (--reward PACK), one of TRL's reward functions (--reward "
    "trl:accuracy_reward), or your own function (--reward file.py:function)"
)


def _put(document: dict[str, Any], key: str, value: Any) -> None:
    *parents, leaf = key.split(".")
    node = document
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def _spec(entry: dict[str, Any]) -> str:
    return f"{entry['id']}@{entry['revision']}"


def _as_typed(key: str, value: Any) -> str:
    if isinstance(value, bool):
        return named.flag(key) if value else "--no-" + named.flag(key)[2:]
    return f"{named.flag(key)} {named.as_yaml(value)}"


def _shares(distinct: Sequence[int], held: int) -> list[float]:
    total = sum(distinct)
    quotas = [d * held / total for d in distinct]
    counts = [min(max(1, math.floor(q)), d - 1) for q, d in zip(quotas, distinct, strict=True)]
    for i in sorted(range(len(distinct)), key=lambda i: math.floor(quotas[i]) - quotas[i]):
        if sum(counts) >= held:
            break
        if counts[i] < distinct[i] - 1:
            counts[i] += 1
    return [
        c / d if c > 0 else SPLIT_DEFAULTS["unseen"] for c, d in zip(counts, distinct, strict=True)
    ]


def _mix_weights(text: str | None, sources: int) -> list[float] | None:
    if text is None:
        return None
    if sources < 2:
        raise ActuatorRefusal(
            f"--mix-weights {text} says how to mix several datasets, and you gave one. Give "
            "several (actuator train A.jsonl B.jsonl --mix-weights 0.7,0.3), or leave out "
            "--mix-weights. Nothing was written."
        )
    try:
        weights = [float(part) for part in text.split(",")]
    except ValueError:
        weights = []
    if len(weights) != sources or not all(math.isfinite(w) and w > 0 for w in weights):
        raise ActuatorRefusal(
            f"--mix-weights {text}: give one positive number per dataset, in the order the "
            f"datasets are named, separated by commas ({sources} datasets, so for example "
            f"--mix-weights {','.join(['1'] * sources)}). Nothing was written."
        )
    return weights


def _reward(spec: str | None) -> str | None:
    if not spec:
        return spec
    entries = []
    for item in spec.split(","):
        head, equals, weight = item.rpartition("=")
        entry = (head if equals else item).strip()
        path, colon, function = entry.rpartition(":")
        if entry.startswith(("env:", "judge:", "trl:")):
            pass
        elif colon and function and path.endswith(".py"):
            entry = f"{Path(path).expanduser().resolve()}:{function}"
        else:
            if entry.startswith("rm:"):
                rm_target = entry.removeprefix("rm:").strip()
                if rm_target:
                    local = Path(rm_target).expanduser()
                    if local.exists():
                        entry = f"rm:{local.resolve()}"
        entries.append(f"{entry}={weight.strip()}" if equals else entry)
    return ",".join(entries)


def _stored_in_4bit(model: str, *, gguf_file: str | None = None) -> bool:
    if is_gguf_source(model, gguf_file):
        return False
    from actuator.recipes import memory

    try:
        return (
            memory.stored_quantization(memory.read_config(model, gguf_file=gguf_file)) is not None
        )
    except memory.Unavailable:
        return False


def _not_dense_unscaled(model: str) -> str | None:
    from actuator.recipes import memory

    try:
        config = memory.read_config(model)
    except memory.Unavailable as why:
        return f"TRL's default (off): {model}'s config.json could not be read ({why})"
    text = config.get("text_config", config)
    family = text.get("model_type") if isinstance(text, dict) else None
    if family in DENSE_UNSCALED_MODEL_TYPES:
        return None
    return (
        f"TRL's default (off): {model}'s text model type is {family!r}, which is not "
        f"on the list of dense families whose chunked log-probabilities are the model's own "
        f"logits ({', '.join(sorted(DENSE_UNSCALED_MODEL_TYPES))}; a Mixture-of-Experts model "
        "or one that scales its logits after the head is not)"
    )


def _is_mlx_incompatible(key: str, value: Any, *, include_quant_and_kv: bool = False) -> bool:
    field = key.removeprefix("training.")
    return (
        (
            field in (*MLX_HARD_UNSUPPORTED, "qat_warmup_steps", "fp8_training", "vram_limit_gb")
            and value not in (None, False, 0)
        )
        or (field == "offload_layers" and offload_layers_active(value))
        or (field == "cpu_offload_activations" and value is True)
        or (field == "engram_offload" and value not in (None, "none"))
        or (field == "vllm_weight_sharing" and vllm_weight_sharing_active(value))
        or (field == "optim" and is_custom_optimizer(value))
        or (field in ("actgra_rank", "actgra_remainder_bits") and value is not None)
        or (field == "gguf_packed" and value is True)
        or (key == "gguf_file" and bool(value))
        or (
            include_quant_and_kv
            and (
                (key == "quantization" and value != "affine4")
                or (field == "rollout_kv_cache" and rollout_kv_cache_mode(value) is not None)
            )
        )
    )


def _not_taken_by(
    document: dict[str, Any], kind: str, engine: str | None, key: str, value: Any = None
) -> str | None:
    field = key.removeprefix("training.")
    if engine == "mlx" and _is_mlx_incompatible(key, value, include_quant_and_kv=True):
        return "the mlx engine"
    if key == "quantization":
        tr = document.get("training") or {}
        if is_gguf_source(str(document.get("model", "")), document.get("gguf_file")):
            return "a packed GGUF model, which is already quantized,"
        if tr.get("qat_scheme") is not None:
            return "training.qat_scheme (QAT requires 16-bit base weights)"
        if tr.get("fp8_training") is not None:
            return "training.fp8_training (FP8 training requires 16-bit base weights)"
        if engine != "mlx" and value == "affine4":
            return "an engine other than mlx"
        if _stored_in_4bit(str(document.get("model", ""))):
            return "a checkpoint stored in 4 bits, which holds its base in 4 bits already,"
        return None if "lora" in document else kind
    if key == "training.packing":
        return None if kind == "sft" else kind
    on_policy = document.get("training", {}).get("distill_on_policy")
    if (
        kind == "distill"
        and field in ("use_vllm", "vllm_mode", "vllm_weight_sharing")
        and not on_policy
    ):
        return "distillation without training.distill_on_policy"
    if (
        field in ("use_vllm", "vllm_mode", "vllm_weight_sharing")
        and (document.get("training") or {}).get("gguf_packed") is not False
        and is_gguf_source(str(document.get("model", "")), document.get("gguf_file"))
    ):
        return "a packed GGUF model (vLLM cannot sync packed GGUF weights)"
    if kind == "distill" and field == "activation_offloading" and on_policy:
        return "on-policy distillation (DistillationConfig has no activation_offloading)"
    kinds = TOGGLE_KINDS.get(field)
    return None if kinds is None or kind in kinds[0] else kind


def _gate_comment(spec: str, *, tasks: bool = False) -> str:
    head = f"preserve: {spec} (no-regression)"
    tail = "(--strict-gate blocks export on regression)"
    if spec == DEFAULT_EVAL:
        return (
            f"{head}: compares original vs trained on "
            f"{'held-out environment tasks' if tasks else 'unseen held-out rows'} {tail}"
        )
    if spec.startswith("lm-eval:"):
        return (
            f"{head}: evaluates original vs trained on lm-eval task "
            f"{spec.removeprefix('lm-eval:')} {tail}"
        )
    return f"{head}: evaluates original vs trained on probe pack {spec} {tail}"


def _example(spec: str) -> str:
    if not spec.startswith(EXAMPLE):
        return spec
    shipped = resources.files("actuator.examples")
    names = sorted(
        p.name.removesuffix(".jsonl") for p in shipped.iterdir() if p.name.endswith(".jsonl")
    )
    name = spec.removeprefix(EXAMPLE)
    if name not in names:
        raise ActuatorRefusal(
            (
                f"--data {spec}: no shipped example is named {name!r}; shipped: "
                f"{', '.join(EXAMPLE + n for n in names)}. Nothing was written."
            )
        )
    return str(shipped / f"{name}.jsonl")


def _model(flag: str, spec: str, comments: list[str], warned: list[Note]) -> str:
    path = Path(spec).expanduser()
    if path.exists():
        return str(path.resolve())
    if looks_like_local_dataset_path(spec):
        raise ActuatorRefusal(
            f"--{flag} {spec}: {path.resolve()} does not exist, and a path is never looked "
            f"up on the Hub. Point --{flag} at a model directory, or give a Hub id as "
            "owner/repo@revision. Nothing was written."
        )
    if hub_source(spec)[1] is None:
        comments.append(
            f"NOTE --{flag} {spec} is not pinned: the run's receipt records the exact revision "
            "it used, but a later run may resolve a changed main; pin it as "
            "owner/repo@<revision> to keep runs on one revision"
        )
        warned.append(
            (
                (
                    f"{'the teacher ' if flag == 'teacher' else ''}{spec} is not pinned to a "
                    f"revision, so a later run may get a changed model: give it as {spec}@<revision>"
                ),
                (
                    f"{'The teacher' if flag == 'teacher' else 'The model'} {hub_source(spec)[0]} is "
                    "used as it is on Hugging Face today, so a later run may get a changed model."
                ),
            )
        )
    return spec
