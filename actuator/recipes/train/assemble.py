"""Document assembly, model selection, split emission, and harness synthesis dispatch."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.data.cli import SPLIT_DEFAULTS
from actuator.data.rows import Validated, mix, split, write_split
from actuator.errors import ActuatorRefusal
from actuator.eval.heldout import MIN_HELDOUT_ROWS, held_back
from actuator.recipes import hardware
from actuator.recipes.schema import (
    ASYNC_IMPORTANCE_SAMPLING_MODE,
    TrainingSettings,
    is_gguf_source,
)
from actuator.recipes.train._assemble_doc import (
    _append_device_and_prompt_comments,
    _apply_budget_and_auto_lr,
    _build_base_document,
    _configure_engine_and_defaults,
    _enable_control_preserve as _enable_control_preserve,
)
from actuator.recipes.train.constants import (
    _GRPO_VLLM_WHY,
    _RULE,
    RECIPE_FILENAME,
    Note,
    _gate_comment,
    _model,
    _put,
    _shares,
    _spec,
    _stored_in_4bit,
)
from actuator.recipes.train.fitting import (
    _fit_memory,
    _fit_two_gpus,
    _fit_vllm,
    _FitContext,
    _mlx_refusal,
    _processes,
    _put_named,
)
from actuator.recipes.train.harness import _play_tasks, _synthesize_harness_pipeline
from actuator.recipes.train.render import _compile_epochs, _data_comments, _refuse_overlap


def _query_group_by(kind: str, rows: list[Any]) -> str | None:
    return (
        "query"
        if (
            kind in ("embed", "rerank")
            and rows
            and all(isinstance(r, Mapping) and str(r.get("query") or "").strip() for r in rows)
        )
        else None
    )


def _cut_split(
    ctx: Any, select_best: bool
) -> tuple[Validated, dict[str, list[int]], dict | None, dict]:
    if not ctx.sources:
        return ctx.rows, {"train": [], "unseen": []}, None, {"dev": 0.0, "unseen": 0.0}
    if ctx.skip_split and not select_best:
        if len(ctx.sources) == 1:
            return (
                ctx.sources[0],
                {"train": list(range(len(ctx.sources[0].rows))), "unseen": []},
                None,
                {"dev": 0.0, "unseen": 0.0},
            )
        each = [{"train": list(range(len(s.rows))), "unseen": []} for s in ctx.sources]
        mixed, parts, record = mix(ctx.sources, each, weights=ctx.weights, seed=ctx.seed)
        return mixed, parts, record, {"dev": 0.0, "unseen": 0.0}
    dev = (
        ctx.typed_dev
        if ctx.typed_dev is not None
        else (SPLIT_DEFAULTS["dev"] if select_best else 0.0)
    )
    held = held_back(ctx.total_distinct, ctx.typed_unseen)
    if held:
        shares = _shares(ctx.distinct, held)
        unseen = held / ctx.total_distinct
    else:
        unseen = ctx.typed_unseen if ctx.typed_unseen is not None else SPLIT_DEFAULTS["unseen"]
        shares = [unseen] * len(ctx.sources)
    each = []
    for src, sh in zip(ctx.sources, shares, strict=True):
        gb = _query_group_by(ctx.kind, src.rows)
        eff_sh = sh
        if gb is not None:
            n_g = len({str(r["query"]).strip() for r in src.rows})
            if n_g >= 10 and round(n_g * eff_sh) < MIN_HELDOUT_ROWS:
                eff_sh = min(0.3, MIN_HELDOUT_ROWS / n_g)
        each.append(
            split(src.rows, shape=src.shape, seed=ctx.seed, dev=dev, unseen=eff_sh, group_by=gb)
        )
    fractions = {"dev": dev, "unseen": unseen}
    if len(ctx.sources) == 1:
        return ctx.sources[0], each[0], None, fractions
    mixed, parts, record = mix(ctx.sources, each, weights=ctx.weights, seed=ctx.seed)
    return mixed, parts, record, fractions


def _assemble_document(
    ctx: Any, model: str, refused: tuple[str, str] | None, *, fit: bool = True
) -> tuple[dict[str, Any], list[str], tuple, list[Note]]:
    comments: list[str] = []
    warned: list[Note] = []
    document, gguf_file = _build_base_document(ctx, model, comments)
    engine, available, mine = _configure_engine_and_defaults(
        ctx, document, model, gguf_file, refused, comments, warned
    )
    _put_named(
        document,
        comments,
        mine,
        ctx.names,
        ctx.typed,
        ctx.kind,
        engine,
        available,
        warned,
        images=ctx.images,
    )
    if ctx.picked is not None:
        document["named_recipes"]["chosen"] = {
            "transform.reward": f"{ctx.picked[0]}: {ctx.picked[1]}"
        }
    if ctx.tasks and ctx.kind == "grpo":
        _play_tasks(
            document,
            comments,
            ctx.typed,
            mine,
            harness=ctx.eff_harness,
            machine=ctx.machine,
            gpus=ctx.gpus,
        )
    offload = bool(getattr(ctx.args, "fsdp_offload", False))
    defer_vllm = (
        fit
        and ctx.gpus == 2
        and ctx.kind == "grpo"
        and ctx.eff_harness is not None
        and bool(document.get("training", {}).get("use_vllm"))
        and not ({"training.use_vllm", "training.vllm_mode"} & set(ctx.typed))
        and hardware.vllm_fits(
            ctx.machine,
            {**document, "training": {**document["training"], "vllm_mode": "async"}},
            processes=1,
        )
        is None
    )
    if not defer_vllm:
        _fit_vllm(document, comments, ctx.typed, ctx.machine, ctx.gpus)
    if fit:
        _fit_two_gpus(
            document,
            comments,
            ctx.typed,
            ctx.machine,
            ctx.gpus,
            kind=ctx.kind,
            engine=engine,
            offload=offload,
            out=ctx.out,
            strict_eval=ctx.strict_eval,
        )
    if defer_vllm and document.get("training", {}).get("vllm_mode") != "async":
        _fit_vllm(document, comments, ctx.typed, ctx.machine, ctx.gpus)
    if (
        ctx.kind == "grpo"
        and document.get("training", {}).get("vllm_mode") == "async"
        and "vllm_importance_sampling_mode" not in (document.get("trainer_args") or {})
    ):
        comments.append(
            (
                "trainer_args.vllm_importance_sampling_mode: defaults to "
                f"{ASYNC_IMPORTANCE_SAMPLING_MODE} under async vLLM"
            )
        )
    processes = _processes(document, ctx.gpus, typed=ctx.typed)
    if fit:
        _fit_memory(
            _FitContext(
                document,
                comments,
                ctx.typed,
                ctx.machine,
                processes,
                ctx.kind,
                engine,
                offload,
                available,
                ctx.out,
                warned,
                ctx.strict_eval,
            )
        )
    if getattr(ctx.args, "early_stop", False):
        if "training.select_best" not in ctx.typed:
            _put(document, "training.select_best", True)
            comments.append(
                "training.select_best=True: enabled by --early-stop so a dev split is evaluated"
            )
        if "training.early_stopping_patience" not in ctx.typed:
            _put(document, "training.early_stopping_patience", 3)
            comments.append(
                (
                    "training.early_stopping_patience=3: TRL EarlyStoppingCallback patience "
                    "for --early-stop"
                )
            )
    split_ = _cut_split(ctx, bool(document.get("training", {}).get("select_best")))
    if (
        ctx.sources
        and ctx.typed_unseen is not None
        and not (ctx.skip_split and not document.get("training", {}).get("select_best"))
    ):
        held = held_back(ctx.total_distinct, ctx.typed_unseen)
        raw_count = round(ctx.total_distinct * ctx.typed_unseen)
        if held and held > raw_count:
            cli_note = (
                f"--unseen {ctx.typed_unseen:g} is {raw_count} of your {ctx.total_distinct:,} "
                f"distinct examples, below the {MIN_HELDOUT_ROWS} a verdict needs, so {held} "
                "are held back."
            )
            plain_note = (
                f"Your held-back share ({ctx.typed_unseen:g}) is {raw_count} of your "
                f"{ctx.total_distinct:,} distinct examples, below the {MIN_HELDOUT_ROWS} a "
                f"verdict needs, so {held} are held back."
            )
            comments.append(f"unseen={held}: {cli_note}")
            warned.append((cli_note, plain_note))
    if document.get("training", {}).get("select_best") and ctx.sources and "dev" not in split_[1]:
        raise ActuatorRefusal(
            (
                "training.select_best keeps the checkpoint scoring best on development rows, "
                "and --dev 0 left no development split. Drop --dev 0 or switch select_best "
                "off. Nothing was written."
            )
        )
    _compile_epochs(
        document, comments, ctx.typed, mine, ctx.kind, ctx.rows, len(split_[1]["train"]), processes
    )
    _apply_budget_and_auto_lr(ctx, document, comments, processes)
    _append_device_and_prompt_comments(ctx, document, engine, comments)
    if "training" in document:
        order = list(TrainingSettings.model_fields)
        document["training"] = dict(
            sorted(document["training"].items(), key=lambda item: order.index(item[0]))
        )
    document["report"] = str(ctx.out)
    return document, comments, split_, warned


def _select_model_and_emit(ctx: Any) -> tuple[dict[str, Any], list[str], Path]:
    model_notes: list[str] = []
    if ctx.args.model:
        model = _model("model", ctx.args.model, model_notes, ctx.unpinned)
        gguf_arg = ctx.typed.get("gguf_file") or getattr(ctx.args, "gguf_file", None)
        ff = (
            "--full-finetuning"
            if ctx.full
            else (f"--optim {ctx.custom_opt.name}" if ctx.actgra_full else "--full-finetuning")
        )
        if (ctx.full or ctx.actgra_full) and is_gguf_source(model, gguf_arg):
            raise ActuatorRefusal(
                (
                    f"{ff} trains every weight of the model, and {ctx.args.model} is a packed "
                    f"GGUF model where only a LoRA adapter trains. Leave out {ff} to train a "
                    "LoRA adapter on it, or train a 16-bit HF checkpoint. Nothing was "
                    "written."
                )
            )
        if (ctx.full or ctx.actgra_full) and _stored_in_4bit(model, gguf_file=gguf_arg):
            raise ActuatorRefusal(
                (
                    f"{ff} trains every weight of the model, and {ctx.args.model} is stored "
                    f"in 4 bits, where only a LoRA adapter trains. Leave out {ff} to train an "
                    "adapter on it, or train the model's 16-bit original. Nothing was "
                    "written."
                )
            )
    elif ctx.kind in ("decision", "router"):
        model = "Qwen/Qwen3-0.6B"
    else:
        entry, why = hardware.default_model(
            ctx.machine, None, processes=ctx.gpus, strict_eval=ctx.strict_eval
        )
        if entry is None:
            raise ActuatorRefusal(f"No --model given, and {why}. Nothing was written.")
        model = _spec(entry)
    document, comments, split_, warned = _assemble_document(
        ctx, model, None, fit=bool(ctx.args.model)
    )
    if not ctx.args.model and ctx.kind not in ("decision", "router"):
        tr = document.get("training", {})
        keep = (
            ctx.kind == "grpo"
            and bool(ctx.composed.get("training.use_vllm", (False,))[0])
            and not ({"training.use_vllm", "training.vllm_mode"} & set(ctx.typed))
            and not tr.get("use_vllm")
            and ctx.vllm_unavailable() is None
            and not (
                document.get("quantization") == "nf4"
                and hardware.vllm_4bit_unavailable(server=False)
            )
        )
        entry, why = hardware.default_model(
            ctx.machine,
            ({**document, "training": {**tr, "use_vllm": True}} if keep else document),
            processes=ctx.gpus,
            strict_eval=ctx.strict_eval,
        )
        assert entry is not None
        model = _spec(entry)
        document, comments, split_, warned = _assemble_document(ctx, model, None)
        if keep and document.get("training", {}).get("use_vllm"):
            why = f"{why}; {_GRPO_VLLM_WHY}"
        model_notes.append(f"model={model}: no --model given; {why}")
    folder = ctx.train_rows.parent
    source_str = " + ".join(
        str(loc.resolve()) if loc is not None else spec
        for spec, loc in zip(ctx.data, ctx.locals_, strict=True)
    )

    def written(sp: tuple, evals: list[str]) -> dict[str, Any]:
        mixed, parts, rec, fracs = sp
        return write_split(
            mixed,
            parts,
            folder,
            source=source_str,
            seed=ctx.seed,
            fractions=fracs,
            evals=evals,
            columns=ctx.columns,
            mix=rec,
            system_prompt=ctx.system_prompt,
            group_by=_query_group_by(ctx.kind, mixed.rows),
        )

    record: dict[str, Any] | None = None
    result_path = (
        Path(document["transform"]["dataset"])
        if document["transform"].get("dataset")
        else folder / "train.jsonl"
    )
    if not ctx.dry_run:
        if (
            not ctx.skip_split
            and document.get("training", {}).get("engine") == "mlx"
            and "training.engine" not in ctx.typed
        ):
            written(split_, [])
            why_mlx = _mlx_refusal(document, folder / "train.jsonl", ctx.out / RECIPE_FILENAME)
            if why_mlx:
                document, comments, split_, warned = _assemble_document(
                    ctx, model, ("mlx", why_mlx)
                )
        if ctx.sources and (
            not ctx.skip_split
            or document["transform"].get("dataset") == str(ctx.train_rows.resolve())
        ):
            eval_checks = (
                [ctx.eval_spec] if (ctx.eval_mode != "none" and not ctx.skip_split) else []
            )
            record = written(split_, eval_checks)
            if eval_checks:
                _refuse_overlap(record, split_, ctx.sources, ctx.raw_data, ctx.eval_spec)
            if ctx.tasks and ctx.managed_env is None:
                document["transform"]["environment"] = record["source"]["path"]
            result_path = folder / "train.jsonl"
    elif len(ctx.sources) > 1:
        record = written(split_, [])
        result_path = folder / "train.jsonl"
    if ctx.split_advisory:
        ctx.head.append(f"eval_mode={ctx.eval_mode}: {ctx.split_advisory}")
        warned.append((ctx.split_advisory, ctx.plain_advisory or ctx.split_advisory))
    if ctx.args.goal == "auto" and ctx.managed_env is None:
        ctx.head.append(f"transform.kind={ctx.kind}: inferred from {ctx.rows.shape} data ({_RULE})")
    if ctx.managed_env is not None:
        ctx.head.append(
            f"transform.environment={ctx.managed_env}: interactive RL rollout environment"
        )
    elif ctx.tasks:
        ctx.head.append(
            f"transform.environment={document['transform']['environment']}: container task set"
        )
    if ctx.eval_mode == "none":
        ctx.head.append("eval_mode=none: evaluation skipped; training uses 100% of rows")
    elif not ctx.skip_split:
        ctx.head.append(_gate_comment(ctx.eval_spec, tasks=ctx.tasks))
    if ctx.judge:
        ctx.head.append(
            f"judge={ctx.judge}: blind position-swapped pairwise LLM judge on unseen examples"
        )
    data_unpinned: list[Note] = []
    if ctx.sources:
        ctx.head += _data_comments(
            ctx,
            split_,
            data_unpinned,
            tasks=record["source"]["path"] if (ctx.tasks and record is not None) else None,
        )
    if ctx.notices is not None:
        ctx.notices += [*data_unpinned, *ctx.unpinned, *warned]
    if ctx.split_counts is not None and ctx.sources:
        ctx.split_counts.update({part: len(rows_in) for part, rows_in in split_[1].items()})
    ctx.args.gpus = _processes(document, ctx.gpus, typed=ctx.typed)
    all_comments = model_notes + ctx.head + comments
    if ctx.wants_harness_pipeline or (ctx.eff_harness is not None and ctx.eval_mode != "none"):
        assert ctx.eff_harness is not None
        p_doc, p_com = _synthesize_harness_pipeline(
            document,
            dataset_spec=ctx.managed_env
            or str(
                document["transform"].get("environment")
                or document["transform"].get("dataset")
                or ctx.shown
            ),
            harness=ctx.eff_harness,
            coopt=ctx.eff_coopt,
            harness_opt=ctx.eff_harness_opt,
            guard=ctx.eff_guard,
            efficiency_shaping=ctx.eff_efficiency_shaping,
            reflection_model=ctx.eff_reflection_model,
            reflection_api_base=ctx.eff_reflection_api_base,
            out=ctx.out,
        )
        return p_doc, all_comments + p_com, result_path
    return document, all_comments, result_path
