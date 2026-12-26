"""Score a model on lm-eval tasks, keeping the outcome of every question."""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from actuator.audit.evidence import digest_bytes
from actuator.errors import ActuatorRefusal, install_command
from actuator.text.thinking import strip_thinking


class EvalRefusal(ActuatorRefusal, RuntimeError):
    """The optional evaluator is absent or its result cannot support a score."""


_NO_CHAT_TEMPLATE = {"mmlu", "mmlu_stem", "leaderboard_musr", "gsm8k_ll"}
_STRIP_THINK = {"ifeval", "ifbench"}
_FEWSHOT = {
    **dict.fromkeys(("mmlu", "mmlu_stem", "gsm8k", "gsm8k_ll"), 5),
    **dict.fromkeys(("mmlu_redux_generative", "ifeval", "humaneval_plus"), 0),
    "gsm8k_cot": 8,
}
_SECTIONS = ("results", "groups", "samples", "n-samples", "configs", "versions")
_NO_LM_EVAL = f"Judging with an lm-eval task needs lm-eval>=0.4.12; run {install_command('eval')}."
_OTHERS = "with heldout, or with a probe pack"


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
        if not self.model or not self.tasks:
            raise ValueError("model and tasks must not be empty")
        if self.limit is not None and self.limit <= 0:
            raise ValueError(f"limit must be positive when declared, got {self.limit}")


@dataclass(frozen=True)
class EvalReport:
    config: EvalConfig
    metrics: Mapping[str, float]
    raw: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        config = {**asdict(self.config), "tasks": list(self.config.tasks)}
        del config["vllm"]
        return {"config": config, "metrics": dict(self.metrics), "raw": dict(self.raw)}


def _model_source(config: EvalConfig, loaded: tuple[Any, Any] | None) -> dict[str, Any]:
    thinking = {"chat_template_args": {"enable_thinking": config.enable_thinking}}
    if loaded is not None and not config.vllm:
        from lm_eval.models.huggingface import HFLM

        return {
            "model": HFLM(
                pretrained=loaded[0], tokenizer=loaded[1], batch_size=config.batch_size, **thinking
            )
        }
    named: dict[str, Any] = {
        "pretrained": config.model,
        "dtype": config.dtype,
        **thinking,
        **(
            {"seed": config.seed}
            if config.vllm
            else ({"local_files_only": True} if Path(config.model).exists() else {})
        ),
        **{k: getattr(config, k) for k in ("revision", "tokenizer") if getattr(config, k)},
    }
    return {"model": "vllm" if config.vllm else "hf", "model_args": named}


def _task_manager(task: str, include_path: str | None, metadata: Mapping[str, Any]) -> Any:
    from lm_eval.api.filter import Filter
    from lm_eval.tasks import TaskManager

    if task not in _STRIP_THINK:
        return TaskManager(include_path=include_path, metadata=dict(metadata))

    class DropThinking(Filter):
        def apply(self, resps: Any, docs: Any) -> list[list[Any]]:
            return [[strip_thinking(x) if isinstance(x, str) else x for x in row] for row in resps]

    def pipelines(item: Any) -> list[Any]:
        return (
            [f for c in item.values() for f in pipelines(c)]
            if isinstance(item, Mapping)
            else list(getattr(item, "_filters", ()))
        )

    class Manager(TaskManager):
        def load(self, task_specs: Any) -> Any:
            tasks = super().load(task_specs)
            found = pipelines(tasks)
            if not found:
                raise EvalRefusal(
                    f"{task} loaded without a filter pipeline for reasoning-block cleanup"
                )
            for pipeline in found:
                pipeline.filters.insert(0, functools.partial(DropThinking))
            return tasks

    return Manager(include_path=include_path, metadata=dict(metadata))


def run_lm_eval(config: EvalConfig, *, loaded: tuple[Any, Any] | None = None) -> EvalReport:
    try:
        from lm_eval.evaluator import simple_evaluate
    except ImportError as exc:
        raise EvalRefusal(
            "probe.task needs lm-eval. Install the eval extra; no benchmark ran."
        ) from exc
    source = _model_source(config, loaded)
    raw: dict[str, Any] = {s: {} for s in _SECTIONS}
    seeds = dict.fromkeys(
        ("random_seed", "numpy_random_seed", "torch_random_seed", "fewshot_random_seed"),
        config.seed,
    )
    for task in config.tasks:
        try:
            found = simple_evaluate(
                **source,
                tasks=[task],
                task_manager=_task_manager(
                    task, config.include_path, source.get("model_args") or {}
                ),
                apply_chat_template=config.apply_chat_template and task not in _NO_CHAT_TEMPLATE,
                batch_size=config.batch_size,
                limit=config.limit,
                samples=config.samples,
                gen_kwargs={"do_sample": False, "temperature": 0.0, "top_p": 1.0},
                log_samples=config.log_samples or task in _STRIP_THINK,
                device=config.device,
                **({"num_fewshot": _FEWSHOT[task]} if task in _FEWSHOT else {}),
                **seeds,
            )
        except ImportError as exc:
            raise EvalRefusal(_missing_package(task, exc)) from None
        if (config.device or "cuda") == "cuda":
            from lm_eval.models.utils_hf import clear_torch_cache

            clear_torch_cache()
        for section, merged in raw.items():
            merged.update(found.get(section) or {})
    metrics = extract_task_scalars(raw)
    missing = sorted(set(config.tasks) - set(metrics))
    if missing:
        raise EvalRefusal(f"lm-eval returned no finite score for {missing}.")
    return EvalReport(config, metrics, raw)


def _missing_package(task: str, exc: ImportError) -> str:
    said = " ".join(str(exc).split()).rstrip(".") or type(exc).__name__
    return f"lm-eval could not load task {task!r} ({said}); install `pip install 'lm-eval[tasks]'`."


def _problem(manager: Any, task: str, include_path: str | None) -> str | None:
    if task in manager.all_groups or task in manager.all_tags:
        return f"lm-eval:{task} is a task group (no per-question outcomes); name one subtask instead (e.g. gsm8k)."
    if task not in manager.all_subtasks:
        return f"lm-eval has no task named {task}{f' (nor under {include_path})' if include_path else ''}."
    config = manager.task_index[task].cfg or {}
    if config.get("unsafe_code"):
        return f"lm-eval:{task} runs model-written code; judge with a safe task, {_OTHERS}."
    if "class" in config:
        return (
            f"lm-eval:{task} is Python-defined without declarative per-question metrics; "
            f"judge with a task like gsm8k, {_OTHERS}."
        )
    from lm_eval.api import registry

    metric = first_listed(config)[0]
    first = (config.get("metric_list") or [{}])[0]
    averaged = (
        registry.get_metric_aggregation(metric) is registry.get_aggregation("mean")
        if first.get("aggregation") is None
        else first.get("aggregation") == "mean"
    )
    higher = first.get("higher_is_better")
    if averaged and (registry.is_higher_better(metric) if higher is None else higher) is not False:
        return None
    return (
        f"lm-eval:{task} is scored by {metric} (not per-question higher-is-better); "
        f"judge with a task like gsm8k, {_OTHERS}."
    )


def task_problem(task: str) -> str | None:
    try:
        from lm_eval.tasks.manager import TaskManager

        return _problem(TaskManager(), task, None)
    except ImportError:
        return _NO_LM_EVAL


def first_listed(config: Mapping[str, Any]) -> tuple[str, str]:
    filters = config.get("filter_list")
    kept = str(filters[0]["name"]) if isinstance(filters, list) and filters else "none"
    metrics = config.get("metric_list")
    if metrics:
        return str(metrics[0]["metric"]), kept
    from lm_eval.api.registry import DEFAULT_METRIC_REGISTRY

    return str(DEFAULT_METRIC_REGISTRY[config.get("output_type") or "generate_until"][0]), kept


def task_decontamination_texts(task: str, include_path: str | None = None) -> list[str]:
    try:
        from lm_eval.tasks.manager import TaskManager

        manager = TaskManager(include_path=include_path)
    except ImportError:
        from actuator import engine

        raise EvalRefusal(
            _NO_LM_EVAL,
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": install_command("eval")}),
        ) from None
    problem = _problem(manager, task, include_path)
    if problem:
        raise EvalRefusal(problem)
    try:
        (loaded,) = manager.load([task])["tasks"].values()
    except ImportError as exc:
        raise EvalRefusal(_missing_package(task, exc)) from None
    except (OSError, ValueError) as exc:
        raise EvalRefusal(f"lm-eval could not load task {task!r}: {exc}") from None
    column = loaded.config.doc_to_decontamination_query
    if loaded.should_decontaminate() and column in loaded.features:
        return [str(doc[column]) for doc in loaded.eval_docs]
    return [str(loaded.doc_to_text(doc)) for doc in loaded.eval_docs]


def item_scores(report: EvalReport, task: str) -> list[float] | None:
    config = (report.raw.get("configs") or {}).get(task)
    samples = report.raw["samples"].get(task)
    if config is None or not samples:
        return None
    metric, kept = first_listed(config)
    values = [
        v
        for _, v in sorted((s["doc_id"], s.get(metric)) for s in samples if s.get("filter") == kept)
    ]
    return [float(v) for v in values] if values and all(v in (0, 1) for v in values) else None


def item_digest(report: EvalReport, task: str) -> str:
    asked = {
        (s.get("doc_id"), str(s.get("doc_hash", "")), str(s.get("prompt_hash", "")))
        for s in (report.raw["samples"].get(task) or ())
    }
    return digest_bytes(json.dumps(sorted(asked)).encode())


def extract_task_scalars(result: Mapping[str, Any]) -> dict[str, float]:
    configs = result.get("configs") or {}
    combined = {**(result.get("groups") or {}), **(result.get("results") or {})}
    found: dict[str, float] = {}
    for task, metrics in sorted(combined.items()):
        names = (
            [",".join(first_listed(configs[task]))]
            if task in configs
            else [n for n in metrics if "_stderr," not in n]
        )
        for val in (metrics.get(name) for name in names if "," in name):
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                found[task] = float(val)
                break
    return found
