"""Optional lm-eval spine with explicit per-task settings and reasoning-block cleanup."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, install_command
from actuator.text.thinking import strip_thinking

__all__ = [
    "EvalConfig",
    "EvalRefusal",
    "EvalReport",
    "build_gen_kwargs",
    "build_model_args",
    "extract_task_scalars",
    "first_listed",
    "item_digest",
    "item_scores",
    "postprocess_response",
    "run_lm_eval",
    "strip_think_tags",
    "task_decontamination_texts",
    "task_problem",
    "task_uses_chat_template",
]


class EvalRefusal(ActuatorRefusal, RuntimeError):
    """The optional evaluator is absent or its result cannot support a score."""


_DISABLE_CHAT_TEMPLATE = frozenset({"mmlu", "mmlu_stem", "leaderboard_musr", "gsm8k_ll"})
_STRIP_THINK = frozenset({"ifeval", "ifbench"})
_NUM_FEWSHOT: dict[str, int | None] = {
    "mmlu": 5,
    "mmlu_stem": 5,
    "mmlu_redux_generative": 0,
    "gsm8k": 5,
    "gsm8k_cot": 8,
    "gsm8k_ll": 5,
    "ifeval": 0,
    "leaderboard_musr": None,
    "leaderboard_gpqa_diamond": None,
    "leaderboard_math_hard": None,
    "humaneval_plus": 0,
}
_NO_LM_EVAL = (
    "Judging with an lm-eval task needs lm-eval, which the training engine installs: install "
    f"the training engine from the app, or run {install_command('eval')}."
)


@dataclass(frozen=True)
class EvalConfig:
    model: str
    tasks: tuple[str, ...]
    seed: int = 0
    dtype: str = "bfloat16"
    apply_chat_template: bool = True
    enable_thinking: bool = False
    limit: int | None = None
    batch_size: str | int = "auto"
    device: str | None = None
    include_path: str | None = None
    log_samples: bool = False
    samples: Mapping[str, list[int]] | None = None
    revision: str | None = None
    tokenizer: str | None = None
    vllm: bool = False

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model must not be empty")
        if not self.tasks:
            raise ValueError("tasks must not be empty")
        if self.limit is not None and self.limit <= 0:
            raise ValueError(f"limit must be positive when declared, got {self.limit}")


@dataclass(frozen=True)
class EvalReport:
    config: EvalConfig
    metrics: Mapping[str, float]
    raw: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        c = self.config
        return {
            "config": {
                "model": c.model,
                "tasks": list(c.tasks),
                "seed": c.seed,
                "dtype": c.dtype,
                "apply_chat_template": c.apply_chat_template,
                "enable_thinking": c.enable_thinking,
                "limit": c.limit,
                "batch_size": c.batch_size,
                "device": c.device,
                "include_path": c.include_path,
                "log_samples": c.log_samples,
                "samples": c.samples,
                "revision": c.revision,
                "tokenizer": c.tokenizer,
            },
            "metrics": dict(self.metrics),
            "raw": dict(self.raw),
        }


def task_uses_chat_template(task: str, *, requested: bool) -> bool:
    """Force chat templates off only for the listed log-likelihood tasks."""
    return bool(requested and task not in _DISABLE_CHAT_TEMPLATE)


def strip_think_tags(text: str) -> str:
    """Strip reasoning blocks via :func:`actuator.text.thinking.strip_thinking`."""
    return strip_thinking(text)


def postprocess_response(task: str, text: str) -> str:
    """Strip reasoning blocks for IFEval and IFBench; leave every other task intact."""
    return strip_think_tags(text) if task in _STRIP_THINK else text


def build_gen_kwargs() -> dict[str, Any]:
    """Fixed greedy decoding policy; each task retains lm-eval's own token limit."""
    return {"do_sample": False, "temperature": 0.0, "top_p": 1.0}


def build_model_args(
    model: str,
    *,
    dtype: str,
    enable_thinking: bool,
    revision: str | None = None,
    tokenizer: str | None = None,
) -> dict[str, Any]:
    """Build lm-eval ``HFLM`` model arguments without enabling ``trust_remote_code``."""
    args: dict[str, Any] = {
        "pretrained": model,
        "dtype": dtype,
        "chat_template_args": {"enable_thinking": bool(enable_thinking)},
    }
    if Path(model).exists():
        args["local_files_only"] = True
    args.update({k: v for k, v in (("revision", revision), ("tokenizer", tokenizer)) if v})
    return args


def _inject_strip_think(task_dict: Mapping[str, Any]) -> int:
    filter_base = importlib.import_module("lm_eval.api.filter").Filter

    class StripThinkFilter(filter_base):
        def apply(self, resps: Any, docs: Any) -> list[list[Any]]:
            del docs
            return [
                [
                    postprocess_response("ifeval", item) if isinstance(item, str) else item
                    for item in row
                ]
                for row in resps
            ]

    mutated = 0

    def walk(item: Any) -> None:
        nonlocal mutated
        if isinstance(item, Mapping):
            for child in item.values():
                walk(child)
            return
        for ensemble in getattr(item, "_filters", ()):
            ensemble.filters.insert(0, partial(StripThinkFilter))
            mutated += 1

    walk(task_dict)
    return mutated


def _load_runner() -> Callable[..., Mapping[str, Any]] | None:
    try:
        evaluator = importlib.import_module("lm_eval.evaluator")
    except ImportError:
        return None

    def evaluate(**kwargs: Any) -> Mapping[str, Any]:
        tasks = kwargs.get("tasks") or ()
        task = tasks[0] if len(tasks) == 1 else None
        if task not in _STRIP_THINK:
            return evaluator.simple_evaluate(**kwargs)
        from lm_eval.tasks import TaskManager

        class StripThinkTaskManager(TaskManager):
            def load(self, task_specs: Any) -> Any:
                loaded = super().load(task_specs)
                if _inject_strip_think(loaded) == 0:
                    raise EvalRefusal(
                        (
                            f"{task} loaded without a filter pipeline; the required "
                            "pre-scoring reasoning-block cleanup could not be installed"
                        )
                    )
                return loaded

        model_args = kwargs.get("model_args")
        metadata = dict(model_args) if isinstance(model_args, Mapping) else {}
        include_path = getattr(kwargs.get("task_manager"), "include_path", None)
        kwargs["task_manager"] = StripThinkTaskManager(include_path=include_path, metadata=metadata)
        return evaluator.simple_evaluate(**kwargs)

    return evaluate


def run_lm_eval(
    config: EvalConfig,
    *,
    runner: Callable[..., Mapping[str, Any]] | None = None,
    loaded: tuple[Any, Any] | None = None,
) -> EvalReport:
    """Run each task with its own scoring and generation settings."""
    evaluate = runner or _load_runner()
    if evaluate is None:
        raise EvalRefusal(
            (
                "probe.task needs the optional lm-eval dependency. Install the eval extra, "
                "or inject a simple_evaluate-compatible runner; no benchmark ran."
            )
        )
    if config.vllm:
        source: dict[str, Any] = {
            "model": "vllm",
            "model_args": {
                "pretrained": config.model,
                "dtype": config.dtype,
                "seed": config.seed,
                "chat_template_args": {"enable_thinking": bool(config.enable_thinking)},
                **{
                    k: v
                    for k, v in (("revision", config.revision), ("tokenizer", config.tokenizer))
                    if v
                },
            },
        }
    elif loaded is not None:
        from lm_eval.models.huggingface import HFLM

        model, tokenizer = loaded
        source = {
            "model": HFLM(
                pretrained=model,
                tokenizer=tokenizer,
                batch_size=config.batch_size,
                chat_template_args={"enable_thinking": bool(config.enable_thinking)},
            )
        }
    else:
        source = {
            "model": "hf",
            "model_args": build_model_args(
                config.model,
                dtype=config.dtype,
                enable_thinking=config.enable_thinking,
                revision=config.revision,
                tokenizer=config.tokenizer,
            ),
        }

    merged_raw: dict[str, Any] = {
        k: {} for k in ("results", "groups", "samples", "n-samples", "configs", "versions")
    }
    for task in config.tasks:
        call_kwargs: dict[str, Any] = {
            **source,
            "tasks": [task],
            "apply_chat_template": task_uses_chat_template(
                task, requested=config.apply_chat_template
            ),
            "batch_size": config.batch_size,
            "limit": config.limit,
            "samples": config.samples,
            "gen_kwargs": build_gen_kwargs(),
            "log_samples": config.log_samples or task in _STRIP_THINK,
            "device": config.device,
            "random_seed": config.seed,
            "numpy_random_seed": config.seed,
            "torch_random_seed": config.seed,
            "fewshot_random_seed": config.seed,
        }
        num_fewshot = _NUM_FEWSHOT.get(task)
        if num_fewshot is not None:
            call_kwargs["num_fewshot"] = num_fewshot
        if config.include_path is not None:
            call_kwargs["task_manager"] = _task_manager(config.include_path, call_kwargs)
        try:
            raw = evaluate(**call_kwargs)
        except ImportError as exc:
            raise EvalRefusal(_missing_package(task, exc)) from None
        if runner is None and (config.device or "cuda") == "cuda":
            from lm_eval.models.utils_hf import clear_torch_cache

            clear_torch_cache()
        for key, section in merged_raw.items():
            section.update(dict(raw.get(key) or {}))

    metrics = extract_task_scalars(merged_raw)
    missing = sorted(set(config.tasks) - set(metrics))
    if missing:
        raise EvalRefusal(
            (
                f"lm-eval returned no finite score for {missing}. A missing task result is "
                "not a zero and cannot drive a sensor."
            )
        )
    return EvalReport(config=config, metrics=metrics, raw=merged_raw)


def _task_manager(include_path: str, call_kwargs: Mapping[str, Any]) -> Any:
    from lm_eval.tasks import TaskManager

    ma = call_kwargs.get("model_args")
    return TaskManager(
        include_path=include_path, metadata=dict(ma) if isinstance(ma, Mapping) else None
    )


def _task_index(include_path: str | None) -> Any:
    from lm_eval.tasks import TaskManager

    return TaskManager(include_path=include_path)


def task_problem(task: str, include_path: str | None = None) -> str | None:
    """Why lm-eval cannot judge with ``task``, in a plain sentence, or ``None``."""
    try:
        manager = _task_index(include_path)
    except ImportError:
        return _NO_LM_EVAL
    return _problem(manager, task, include_path)


def _problem(manager: Any, task: str, include_path: str | None) -> str | None:
    if task in manager.all_groups or task in manager.all_tags:
        return (
            f"lm-eval:{task} names a group of several lm-eval tasks, which lm-eval scores "
            "only as an average, so it gives no right-or-wrong outcome per question to "
            "compare. Name one task instead (gsm8k, for example, or one subject of mmlu such "
            "as mmlu_anatomy)."
        )
    if task not in manager.all_subtasks:
        where = f" (nor under {include_path})" if include_path else ""
        return (
            f"lm-eval has no task named {task}{where}. Check the name against lm-eval's task list."
        )
    config = manager.task_index[task].cfg or {}
    if config.get("unsafe_code"):
        return (
            f"lm-eval:{task} scores answers by running the code the model writes, and "
            "Actuator does not run model-written code. Judge with a task that does not run "
            "code, with heldout, or with a probe pack."
        )
    if "class" in config:
        return (
            f"lm-eval:{task} is defined in Python code, so the measures it scores are not "
            "listed in its configuration and the gate cannot check before the run that it "
            "gives a right-or-wrong result per question. Judge with a task scored per "
            "question (gsm8k, for example), with heldout, or with a probe pack."
        )
    from lm_eval.api.registry import get_aggregation, get_metric_aggregation, is_higher_better

    metric, _ = first_listed(config)
    first = (config.get("metric_list") or [{}])[0]
    agg = first.get("aggregation")
    per_question = (
        (agg == "mean")
        if agg is not None
        else (get_metric_aggregation(metric) is get_aggregation("mean"))
    )
    higher = first.get("higher_is_better")
    if not per_question or (is_higher_better(metric) if higher is None else higher) is False:
        return (
            f"lm-eval:{task} is scored first by {metric}, which is not a right-or-wrong "
            "result per question where higher is better (lm-eval combines it over the whole "
            "set), so the gate has no per-question outcome to compare. Judge with a task "
            "scored per question (gsm8k, for example), with heldout, or with a probe pack."
        )
    return None


def first_listed(config: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(metric, filter)``: the measure an lm-eval task lists first."""
    filters = config.get("filter_list")
    kept = str(filters[0]["name"]) if isinstance(filters, list) and filters else "none"
    metrics = config.get("metric_list")
    if metrics:
        return str(metrics[0]["metric"]), kept
    from lm_eval.api.registry import DEFAULT_METRIC_REGISTRY

    return str(DEFAULT_METRIC_REGISTRY[config.get("output_type") or "generate_until"][0]), kept


def task_decontamination_texts(task: str, include_path: str | None = None) -> list[str]:
    """Return decontamination text per document in document order."""
    loaded = _loaded_task(task, include_path)
    query = loaded.config.doc_to_decontamination_query
    column = query if loaded.should_decontaminate() and query in loaded.features else None
    return [
        str(doc[column] if column is not None else loaded.doc_to_text(doc))
        for doc in loaded.eval_docs
    ]


def _loaded_task(task: str, include_path: str | None) -> Any:
    try:
        manager = _task_index(include_path)
    except ImportError:
        from actuator import engine

        raise EvalRefusal(
            _NO_LM_EVAL,
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": install_command("eval")}),
        ) from None
    problem = _problem(manager, task, include_path)
    if problem is not None:
        raise EvalRefusal(problem)
    try:
        (loaded,) = manager.load([task])["tasks"].values()
    except ImportError as exc:
        raise EvalRefusal(_missing_package(task, exc)) from None
    except (OSError, ValueError) as exc:
        raise EvalRefusal(f"lm-eval could not load task {task!r}: {exc}") from None
    return loaded


def _missing_package(task: str, exc: ImportError) -> str:
    message = " ".join(str(exc).split()).rstrip(".") or type(exc).__name__
    return (
        f"lm-eval could not load task {task!r}: its code needs a package that could not be "
        f"imported ({message}). lm-eval's `tasks` extra installs the packages its tasks need: "
        "pip install 'lm-eval[tasks]'."
    )


def item_scores(report: EvalReport, task: str) -> list[float] | None:
    """Return 0/1 outcomes per document in document order from ``log_samples``, or ``None``."""
    config = dict(report.raw.get("configs") or {}).get(task)
    samples = report.raw.get("samples", {}).get(task)
    if config is None or not samples:
        return None
    metric, kept = first_listed(config)
    values = [
        v
        for _, v in sorted((s["doc_id"], s.get(metric)) for s in samples if s.get("filter") == kept)
    ]
    return (
        None if (not values or any(v not in (0, 1) for v in values)) else [float(v) for v in values]
    )


def item_digest(report: EvalReport, task: str) -> str:
    """Compute a SHA-256 digest over ``(doc_id, doc_hash, prompt_hash)`` for paired checks."""
    samples = report.raw.get("samples", {}).get(task) or ()
    docs = sorted(
        {
            (s.get("doc_id"), str(s.get("doc_hash", "")), str(s.get("prompt_hash", "")))
            for s in samples
        }
    )
    return "sha256:" + hashlib.sha256(json.dumps(docs).encode()).hexdigest()


def extract_task_scalars(result: Mapping[str, Any]) -> dict[str, float]:
    """Return each task's primary scalar score from lm-eval output."""
    out: dict[str, float] = {}
    configs = dict(result.get("configs") or {})
    task_blocks = {**dict(result.get("groups") or {}), **dict(result.get("results") or {})}
    for task, raw_metrics in sorted(task_blocks.items()):
        metrics = dict(raw_metrics or {})
        keys = (
            [",".join(first_listed(configs[task]))]
            if task in configs
            else [str(n) for n in metrics if "_stderr," not in str(n)]
        )
        key = next((k for k in keys if "," in k and _finite_number(metrics.get(k))), None)
        if (key) is not None:
            out[str(task)] = float(metrics[key])
    return out


def _finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )
