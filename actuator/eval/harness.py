"""Optional lm-eval spine with its per-task settings kept explicit: the tasks run without a
chat template, the tasks whose ``<think>`` blocks are stripped before scoring, and each
listed task's few-shot count. Every task generates to lm-eval's own token limit
(:func:`build_gen_kwargs`).

No model or evaluator is imported at module load.  A caller can inject the
``simple_evaluate``-shaped function, which makes the configuration and result
extraction testable offline and keeps an absent optional dependency a refusal.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, install_command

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
    "task_prompts",
    "task_uses_chat_template",
]


class EvalRefusal(ActuatorRefusal, RuntimeError):
    """The optional evaluator is absent or its result cannot support a score."""


_DISABLE_CHAT_TEMPLATE = frozenset(
    {"mmlu", "mmlu_stem", "leaderboard_musr", "gsm8k_ll"}
)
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
_THINK_TAG_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)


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
    """``simple_evaluate``'s device. ``None`` leaves lm-eval's own default, ``"cuda"``,
    which fails to load a model on a machine without CUDA."""
    include_path: str | None = None
    """A directory of task YAML files, lm-eval's ``--include_path``."""
    log_samples: bool = False
    """Keep lm-eval's per-sample results in ``raw["samples"]`` (:func:`item_scores`)."""
    samples: Mapping[str, list[int]] | None = None
    """lm-eval's ``samples``: per task, the indices of the documents to evaluate (with
    ``limit`` unset, lm-eval's own rule). Ascending: lm-eval logs the k-th selected document,
    in document order, as the list's k-th entry (``evaluator.py:637``)."""
    revision: str | None = None
    """The Hub revision ``model`` is pinned at (lm-eval ``HFLM``'s ``revision``); ``None``:
    lm-eval's own default."""
    tokenizer: str | None = None
    """A tokenizer other than ``model``'s own (``HFLM``'s ``tokenizer``), as a recipe's
    ``tokenizer:`` declares one."""
    vllm: bool = False
    """Run the tasks on lm-eval's ``vllm`` model type (``evaluation.vllm``), which loads
    ``model`` into its own vLLM engine, instead of ``hf``."""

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
        return {
            "config": {
                "model": self.config.model,
                "tasks": list(self.config.tasks),
                "seed": self.config.seed,
                "dtype": self.config.dtype,
                "apply_chat_template": self.config.apply_chat_template,
                "enable_thinking": self.config.enable_thinking,
                "limit": self.config.limit,
                "batch_size": self.config.batch_size,
                "device": self.config.device,
                "include_path": self.config.include_path,
                "log_samples": self.config.log_samples,
                "samples": self.config.samples,
                "revision": self.config.revision,
                "tokenizer": self.config.tokenizer,
            },
            "metrics": dict(self.metrics),
            "raw": dict(self.raw),
        }


def task_uses_chat_template(task: str, *, requested: bool) -> bool:
    """Force chat templates off only for the listed log-likelihood tasks."""
    return bool(requested and task not in _DISABLE_CHAT_TEMPLATE)


def strip_think_tags(text: str) -> str:
    return _THINK_TAG_RE.sub("", text).strip()


def postprocess_response(task: str, text: str) -> str:
    """Strip ``<think>`` blocks for IFEval and IFBench; leave every other task intact."""
    return strip_think_tags(text) if task in _STRIP_THINK else text


def build_gen_kwargs() -> dict[str, Any]:
    """The fixed greedy policy, with no token limit. lm-eval merges these settings into each
    generation task's own (``simple_evaluate``'s ``gen_kwargs``, ``update=True``; lm-eval 0.4.13
    ``evaluator.py:308-313``), so each task keeps lm-eval's own limit: the ``max_gen_toks`` its
    configuration sets (ifeval 1,280, ``tasks/ifeval/ifeval.yaml:13``), else the model type's
    default, 256 (``models/huggingface.py:628-629``, ``models/vllm_causallms.py:76``; gsm8k sets
    none, ``tasks/gsm8k/gsm8k.yaml:23-29``). Axolotl's lm-eval passes no generation settings,
    so the same limits stand there (``integrations/lm_eval/cli.py:67-78``)."""
    return {"do_sample": False, "temperature": 0.0, "top_p": 1.0}


def build_model_args(
    model: str,
    *,
    dtype: str,
    enable_thinking: bool,
    revision: str | None = None,
    tokenizer: str | None = None,
) -> dict[str, Any]:
    """lm-eval ``HFLM``'s arguments for a model it loads itself. lm-eval's own defaults
    stand for the rest: ``trust_remote_code`` off (lm-eval 0.4.13
    ``models/huggingface.py:92``), so judging a model never runs code from its repository,
    and the attention the model's config chooses (transformers' default, SDPA where
    supported), not a forced eager one."""
    args: dict[str, Any] = {
        "pretrained": model,
        "dtype": dtype,
        "chat_template_args": {"enable_thinking": bool(enable_thinking)},
    }
    if Path(model).exists():
        args["local_files_only"] = True
    # HFLM's own arguments (lm-eval 0.4.13 models/huggingface.py:77-79), set only when given.
    args.update({k: v for k, v in (("revision", revision), ("tokenizer", tokenizer)) if v})
    return args


def _build_strip_think_filter_class() -> type[Any]:
    """Build the optional lm-eval filter without importing it at module load."""
    import importlib

    filter_base = importlib.import_module("lm_eval.api.filter").Filter

    class StripThinkFilter(filter_base):
        def apply(self, resps: Any, docs: Any) -> list[list[Any]]:
            del docs
            return [
                [postprocess_response("ifeval", item) if isinstance(item, str) else item for item in row]
                for row in resps
            ]

    return StripThinkFilter


def _inject_strip_think(task_dict: Mapping[str, Any]) -> int:
    """Prepend scoped cleanup to every filter ensemble in a task tree."""
    from functools import partial

    strip_filter = _build_strip_think_filter_class()
    mutated = 0

    def walk(item: Any) -> None:
        nonlocal mutated
        if isinstance(item, Mapping):
            for child in item.values():
                walk(child)
            return
        for ensemble in getattr(item, "_filters", ()):
            ensemble.filters.insert(0, partial(strip_filter))
            mutated += 1

    walk(task_dict)
    return mutated


def _load_runner() -> Callable[..., Mapping[str, Any]] | None:
    try:
        import importlib

        evaluator = importlib.import_module("lm_eval.evaluator")
    except ImportError:
        return None

    def evaluate(**kwargs: Any) -> Mapping[str, Any]:
        tasks = kwargs.get("tasks") or ()
        task = tasks[0] if len(tasks) == 1 else None
        if task not in _STRIP_THINK:
            return evaluator.simple_evaluate(**kwargs)

        # lm-eval 0.4.12 removed evaluator.get_task_dict in favor of a caller-
        # supplied TaskManager.  Supplying the manager also keeps this mutation
        # local to one evaluation instead of patching process-global evaluator
        # state while another evaluation may be running.
        from lm_eval.tasks import TaskManager

        class StripThinkTaskManager(TaskManager):
            def load(self, task_specs: Any) -> Any:
                loaded = super().load(task_specs)
                if _inject_strip_think(loaded) == 0:
                    raise EvalRefusal(
                        f"{task} loaded without a filter pipeline; the required "
                        "pre-scoring <think> cleanup could not be installed"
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
    """Run each task with its own scoring and generation settings (:func:`build_gen_kwargs`).

    ``loaded``: a ``(model, tokenizer)`` already loaded, evaluated as it is, through
    lm-eval's ``HFLM``, which takes a ``PreTrainedModel`` and its tokenizer
    (lm-eval 0.4.13 ``models/huggingface.py:217-229``) and then builds no accelerate state
    of its own (``:492-498``): the gate's measurement process scores the model it already
    holds, at the numerics it loaded it in, with no second copy in memory.
    ``config.model``, ``dtype``, ``device``, ``revision`` and ``tokenizer`` then only
    describe it. A model larger than the GPUs arrives already placed, on them first and the
    remainder in this computer's memory (``adapters/trl/measure._spread``), and lm-eval scores
    it where it sits: its own placement options, ``parallelize`` with ``max_cpu_memory``
    (``:98-101``, ``:506-572``), are for a model it loads by name, are refused beside a model
    passed in (``:218-224``), and would add a disk spill (``offload_folder``, ``:572``).

    ``config.vllm``: lm-eval's own ``vllm`` model type, given ``model`` by path and these
    arguments (lm-eval 0.4.13 ``models/vllm_causallms.py:61-91``); ``loaded`` is not used,
    since vLLM loads its own copy, and lm-eval's vLLM backend ignores ``device``."""
    evaluate = runner or _load_runner()
    if evaluate is None:
        raise EvalRefusal(
            "probe.task needs the optional lm-eval dependency. Install the eval "
            "extra, or inject a simple_evaluate-compatible runner; no benchmark ran."
        )
    if config.vllm:
        source = {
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
        lm = HFLM(
            pretrained=model,
            tokenizer=tokenizer,
            batch_size=config.batch_size,
            chat_template_args={"enable_thinking": bool(config.enable_thinking)},
        )
        source: dict[str, Any] = {"model": lm}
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
        key: {}
        for key in ("results", "groups", "samples", "n-samples", "configs", "versions")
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
        if config.include_path is not None:  # what `lm_eval --include_path` builds
            call_kwargs["task_manager"] = _task_manager(config.include_path, call_kwargs)
        try:
            raw = evaluate(
                **call_kwargs,
            )
        except ImportError as exc:  # the task's own code, imported as lm-eval loads the task
            raise EvalRefusal(_missing_package(task, exc)) from None
        if runner is None and (config.device or "cuda") == "cuda":  # None: lm-eval's CUDA
            # lm-eval's own release, which it runs only after its auto batch probe
            # (models/huggingface.py:1037): at a fixed batch size the evaluation's reservation
            # would be kept from other processes, a search's trials included.
            from lm_eval.models.utils_hf import clear_torch_cache

            clear_torch_cache()
        for key, section in merged_raw.items():
            section.update(dict(raw.get(key) or {}))
    metrics = extract_task_scalars(merged_raw)
    missing = sorted(set(config.tasks) - set(metrics))
    if missing:
        raise EvalRefusal(
            f"lm-eval returned no finite score for {missing}. A missing task result "
            "is not a zero and cannot drive a sensor."
        )
    return EvalReport(config=config, metrics=metrics, raw=merged_raw)


def _task_manager(include_path: str, call_kwargs: Mapping[str, Any]) -> Any:
    from lm_eval.tasks import TaskManager

    model_args = call_kwargs.get("model_args")
    metadata = dict(model_args) if isinstance(model_args, Mapping) else None
    return TaskManager(include_path=include_path, metadata=metadata)


def task_problem(task: str, include_path: str | None = None) -> str | None:
    """Why lm-eval cannot judge with ``task``, in a plain sentence, or ``None``; read from
    lm-eval's task index alone, with no dataset download, so a run refuses it before
    anything is spent:

    - lm-eval is not installed;
    - ``task`` names a group or a tag: lm-eval logs per-sample results (``log_samples``)
      for each task and reports a group only as an aggregate of them, so it has no
      right-or-wrong outcome per question to split or pair;
    - lm-eval has no such task;
    - the task scores answers by running the code the model writes (``unsafe_code: true``
      in its config, which lm-eval runs only under ``confirm_run_unsafe_code``,
      ``evaluator.py:520-525``, 0.4.13): Actuator never runs model-written code, so such a
      task would only fail late;
    - the task is defined by a Python class (``class:`` in its YAML, lm-eval's ``PY_TASK``
      index kind, ``tasks/_index.py:154-165``: squadv2, squad_completion, swde, fda, the
      scrolls tasks), whose measures live in code, so no configuration says what the gate
      would pair on;
    - the measure the task lists first (:func:`first_listed`, the one the gate pairs on) is
      not a number per question: its aggregation is not ``mean`` (lm-eval combines it over
      the whole set: a perplexity, a corpus F1, or IFEval's per-instruction lists), or lower
      is better.
    """
    try:
        manager = _task_index(include_path)
    except ImportError:
        return _NO_LM_EVAL
    return _problem(manager, task, include_path)


_NO_LM_EVAL = (
    "Judging with an lm-eval task needs lm-eval, which the training engine installs: install "
    f"the training engine from the app, or run {install_command('eval')}."
)


def _task_index(include_path: str | None) -> Any:
    from lm_eval.tasks import TaskManager

    return TaskManager(include_path=include_path)


def _problem(manager: Any, task: str, include_path: str | None) -> str | None:
    if task in manager.all_groups or task in manager.all_tags:
        return (
            f"lm-eval:{task} names a group of several lm-eval tasks, which lm-eval scores "
            f"only as an average, so it gives no right-or-wrong outcome per question to "
            f"compare. Name one task instead (gsm8k, for example, or one subject of mmlu "
            f"such as mmlu_anatomy)."
        )
    if task not in manager.all_subtasks:
        where = f" (nor under {include_path})" if include_path else ""
        return (
            f"lm-eval has no task named {task}{where}. Check the name against lm-eval's "
            f"task list."
        )
    config = manager.task_index[task].cfg or {}
    if config.get("unsafe_code"):
        return (
            f"lm-eval:{task} scores answers by running the code the model writes, and "
            f"Actuator does not run model-written code. Judge with a task that does not run "
            f"code, with heldout, or with a probe pack."
        )
    if "class" in config:  # lm-eval's own test for a Python-defined task (_index.py:157)
        return (
            f"lm-eval:{task} is defined in Python code, so the measures it scores are not "
            f"listed in its configuration and the gate cannot check before the run that it "
            f"gives a right-or-wrong result per question. Judge with a task scored per "
            f"question (gsm8k, for example), with heldout, or with a probe pack."
        )
    from lm_eval.api.registry import get_aggregation, get_metric_aggregation, is_higher_better

    metric, _filter = first_listed(config)
    first = (config.get("metric_list") or [{}])[0]
    aggregation = first.get("aggregation")
    # A metric_list entry with no aggregation, or no metric_list, takes lm-eval's registered
    # default for the metric (api/task.py:680-689, :730-739), as the run will.
    per_question = (
        aggregation == "mean"
        if aggregation is not None
        else get_metric_aggregation(metric) is get_aggregation("mean")
    )
    higher = first.get("higher_is_better")
    if not per_question or (is_higher_better(metric) if higher is None else higher) is False:
        return (
            f"lm-eval:{task} is scored first by {metric}, which is not a right-or-wrong "
            f"result per question where higher is better (lm-eval combines it over the whole "
            f"set), so the gate has no per-question outcome to compare. Judge with a task "
            f"scored per question (gsm8k, for example), with heldout, or with a probe pack."
        )
    return None


def first_listed(config: Mapping[str, Any]) -> tuple[str, str]:
    """``(metric, filter)``: the measure an lm-eval task lists first, in its own
    configuration's order (the index's parsed YAML before a run, the configuration lm-eval
    records beside its results after one): its ``metric_list``'s first metric, or without
    one the first of lm-eval's defaults for its output type (``api/registry.py:449-456``, as
    ``api/task.py:680-689`` reads them; the output type ``generate_until`` when the YAML
    names none, ``TaskConfig``'s own default, ``config/task.py:119``), under its
    ``filter_list``'s first filter, or without one ``none``, lm-eval's default
    (``api/task.py:776``); lm-eval 0.4.13. The gate pairs on it and
    :func:`extract_task_scalars` reports it: the task's own first measure, never a table of
    Actuator's (IFEval's is ``prompt_level_strict_acc``). A Python-defined task's
    configuration lists none, so :func:`task_problem` refuses it before any run, and this
    never reads one."""
    filters = config.get("filter_list")
    kept = str(filters[0]["name"]) if isinstance(filters, list) and filters else "none"
    metrics = config.get("metric_list")
    if metrics:
        return str(metrics[0]["metric"]), kept
    from lm_eval.api.registry import DEFAULT_METRIC_REGISTRY

    return str(DEFAULT_METRIC_REGISTRY[config.get("output_type") or "generate_until"][0]), kept


def task_prompts(task: str, include_path: str | None = None) -> list[str]:
    """The text of each document lm-eval evaluates for ``task``, in its document order.

    Refuses what :func:`task_problem` refuses, and a task whose data cannot be loaded.
    """
    loaded = _loaded_task(task, include_path)
    return [str(loaded.doc_to_text(doc)) for doc in loaded.eval_docs]


def task_decontamination_texts(task: str, include_path: str | None = None) -> list[str]:
    """The text a contamination check scores for each document lm-eval evaluates for ``task``,
    in its document order: the document's field when the task sets ``should_decontaminate`` and
    its ``doc_to_decontamination_query`` names a dataset column, as lm-eval 0.4.13 reads that
    form (``lm_eval/api/task.py:1169-1170``, ``:1178-1179``; ``truthfulqa_mc1`` names
    ``question``); else the task's rendered prompt (``doc_to_text``).

    Only the column form is read, because lm-eval never calls these declarations (it defines
    ``doc_to_decontamination_query``, ``:1172-1187``, and calls it nowhere) and checks only that
    form, against the task's own columns (``:1178``); a template is unchecked, and ``coqa``'s
    names a field its documents lack (``tasks/coqa/default.yaml:10`` against ``utils.py:11``).
    A limit: a task whose declaration is a template (``arc_easy``, ``coqa``), or which
    declares none (``gsm8k``, ``ifeval``, MMLU's default), is scored on its rendered prompt.

    Loads and refuses as :func:`task_prompts` does.
    """
    loaded = _loaded_task(task, include_path)
    query = loaded.config.doc_to_decontamination_query
    column = query if loaded.should_decontaminate() and query in loaded.features else None
    return [
        str(doc[column] if column is not None else loaded.doc_to_text(doc))
        for doc in loaded.eval_docs
    ]


def _loaded_task(task: str, include_path: str | None) -> Any:
    """``task`` loaded by lm-eval, or the refusal :func:`task_problem` makes, or lm-eval's own
    failure to load its data, in plain words."""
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
    except ImportError as exc:  # the task's own code, imported as lm-eval loads the task
        raise EvalRefusal(_missing_package(task, exc)) from None
    except (OSError, ValueError) as exc:
        raise EvalRefusal(f"lm-eval could not load task {task!r}: {exc}") from None
    return loaded


def _missing_package(task: str, exc: ImportError) -> str:
    """``task``'s own code could not import a package, in lm-eval's words, which name it (and
    often lm-eval's extra for it), with the extra that holds every task's packages. A task's code
    is imported when lm-eval loads the task, not when it indexes it: loading resolves its YAML's
    ``!function`` entries (lm-eval 0.4.13 ``tasks/_factory.py:261``, ``resolve_func=True``),
    which runs the task's module (``tasks/_yaml_loader.py:88``), whose imports raise there (as
    ``minerva_math/utils.py:17-28`` does for ``math_verify``); the index reads the YAML with
    ``resolve_func=False`` (``tasks/_index.py:57-59``, ``:173``), so :func:`task_problem` never
    meets it."""
    message = " ".join(str(exc).split()).rstrip(".") or type(exc).__name__
    return (
        f"lm-eval could not load task {task!r}: its code needs a package that could not be "
        f"imported ({message}). lm-eval's `tasks` extra installs the packages its tasks need: "
        f"pip install 'lm-eval[tasks]'."
    )


def item_scores(report: EvalReport, task: str) -> list[float] | None:
    """The 0/1 outcome of each of ``task``'s documents on the measure the task lists first
    (:func:`first_listed`, read from the configuration lm-eval records beside its results),
    in document order, from the per-sample results of a run with ``log_samples``. ``None``
    when there are none, or when an outcome is not 0 or 1 (a number per question that is not
    right or wrong, as ``truthfulqa_mc2``'s probability; :func:`task_problem` refuses, before
    a run, every first measure that is not a number per question at all)."""
    config = dict(report.raw.get("configs") or {}).get(task)
    samples = report.raw.get("samples", {}).get(task)
    if config is None or not samples:
        return None
    metric, kept = first_listed(config)
    rows = sorted((s["doc_id"], s.get(metric)) for s in samples if s.get("filter") == kept)
    values = [value for _, value in rows]
    if not values or any(value not in (0, 1) for value in values):
        return None
    return [float(value) for value in values]


def item_digest(report: EvalReport, task: str) -> str:
    """One digest over the documents ``task`` was scored on and the prompts they were asked
    in (lm-eval's per-sample ``doc_id``, ``doc_hash`` and ``prompt_hash``, the rendered
    prompt's hash, ``evaluator.py:645-663``): two runs carry the same digest exactly when
    their items are the same documents rendered the same way, so a paired comparison can
    check it, a chat template applied on one side only included."""
    import hashlib
    import json

    samples = report.raw.get("samples", {}).get(task) or ()
    documents = sorted(
        {
            (s.get("doc_id"), str(s.get("doc_hash", "")), str(s.get("prompt_hash", "")))
            for s in samples
        }
    )
    return "sha256:" + hashlib.sha256(json.dumps(documents).encode()).hexdigest()


def extract_task_scalars(result: Mapping[str, Any]) -> dict[str, float]:
    """Each task's score on the measure it lists first (:func:`first_listed`, from the
    configuration lm-eval records beside its results); a group, which has no task
    configuration, on the first measure lm-eval reports for it (its own aggregate order).
    Never a stderr, never a table of Actuator's."""
    out: dict[str, float] = {}
    configs = dict(result.get("configs") or {})
    task_blocks = dict(result.get("groups") or {})
    task_blocks.update(dict(result.get("results") or {}))
    for task, raw_metrics in sorted(task_blocks.items()):
        metrics = dict(raw_metrics or {})
        if task in configs:
            keys = [",".join(first_listed(configs[task]))]
        else:
            keys = [str(name) for name in metrics if "_stderr," not in str(name)]
        key = next((key for key in keys if "," in key and _finite_number(metrics.get(key))), None)
        if key is not None:
            out[str(task)] = float(metrics[key])
    return out


def _finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )
