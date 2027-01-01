"""Fine-tuning on a Mac: SFT with mlx-lm; DPO, ORPO and GRPO with mlx-lm-lora.

:func:`train_to_artifact` writes the rows and a plan, then runs this module on the plan in a child
process. The child calls the trainer's own entry point and gives it Actuator's rows, a learning
rate that continues where a checkpoint stopped, and a callback that reports losses and keeps
resumable checkpoints.
"""

from __future__ import annotations

import functools
import itertools
import json
import math
import shutil
import sys
import tempfile
import time
import types
from collections.abc import Iterator, Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Any, NamedTuple, NoReturn

from actuator.adapters._time_left import TimeLeft
from actuator.adapters.mlx import (
    MLX_WEIGHTS,
    NOT_EXPORTED,
    OPTIMIZERS,
    _config,
    batches,
    common_prefix,
    effective_mlx_export_mode,
    encode_raw,
    fuse_adapter,
    grpo_rewards,
    is_commit,
    is_prequantized_mlx_base,
    mlx_key_notes,
    mlx_unavailable,
    reward_names,
    run_mlx_lm,
    truncate_preference_pair,
)
from actuator.adapters.mlx._peft import mlx_to_peft_adapter
from actuator.data.rows import Validated, conversational, split_parts, validate
from actuator.errors import ActuatorDefect, ActuatorRefusal
from actuator.io.atomic import (
    atomic_stage_dir,
    atomic_write_json,
    atomic_write_jsonl,
    iter_jsonl_lines,
    read_json,
)
from actuator.io.checkpoints import (
    checkpoint_problem,
    read_safetensors_header,
    safetensors_shards,
    safetensors_tensors,
)
from actuator.modeling.probes import render_chat
from actuator.recipes.schema import GRPO_GENERATIONS, ApplianceRecipe, hub_source
from actuator.recipes.schema.fields import AFFINE_BITS
from actuator.runtime._process import as_module, run_module
from actuator.text.thinking import THINK_OPEN_MARKERS

CHECKPOINTS_DIR = "checkpoints"
STOP_FILE = "stop"
_GIB = 1024**3


class ResumePoint(NamedTuple):
    """How far a checkpoint's run had come, and what it saved."""

    step: int = 0
    iteration: int = 0
    adapter: Path | None = None
    optimizer: Path | None = None


def _optimizer(recipe: ApplianceRecipe) -> str:
    return OPTIMIZERS.get(recipe.trainer_settings.optim or "adamw", "adamw")


def _resolved_model_spec(declared: str, snapshot: Path) -> tuple[str, str | None]:
    """The model pinned to the commit its cached ``snapshot`` holds, and that commit."""
    source, revision = hub_source(declared)
    if Path(source).expanduser().exists():
        return declared, None
    if snapshot.parent.name == "snapshots" or is_commit(snapshot.name):
        revision = snapshot.name
    return (f"{source}@{revision}" if revision else source), revision


def resume_point(recipe: ApplianceRecipe, model: str) -> ResumePoint:
    """Where ``training.resume_from_checkpoint`` left off, once it fits the recipe and ``model``."""
    from actuator.recipes.pipeline.types import model_identity

    asked = recipe.trainer_settings.resume_from_checkpoint
    if asked is None:
        return ResumePoint()
    folder = Path(asked).expanduser()

    def refuse(why: str) -> NoReturn:
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {folder} {why}. Nothing was trained."
        )

    if not folder.is_dir():
        refuse("must be an existing MLX checkpoint-<step> directory")
    problem = checkpoint_problem(folder)
    if problem:
        refuse(f"is incomplete ({problem})")
    state = read_json(folder / "trainer_state.json") or {}
    if state.get("engine") != "mlx":
        refuse(f"was saved by engine {state.get('engine')!r}, not 'mlx'")
    config = read_json(folder / "adapter_config.json") or {}
    saved = config.get("lora_parameters")
    lora = recipe.lora
    if "peft_type" in config or not isinstance(saved, dict) or lora is None:
        refuse("is missing valid MLX adapter_config.json / recipe lora: block")
    mismatch = (
        saved.get("rank") != lora.r
        or not math.isclose(saved.get("scale") or 0.0, lora.alpha / lora.r, rel_tol=1e-6)
        or saved.get("keys") is not None
        or config.get("num_layers") not in (None, -1)
        or config.get("fine_tune_type") not in (None, "lora")
    )
    if mismatch:
        refuse(f"LoRA config mismatches recipe (r={lora.r}, alpha={lora.alpha})")
    base = str(state.get("model") or config.get("model"))
    name, commit = model_identity(model)
    saved_name, saved_commit = model_identity(base)
    if saved_name != name or (is_commit(commit) and saved_commit != commit):
        refuse(f"base model {base!r} does not match {model!r}")
    step = state["global_step"]
    iteration = state.get("iteration", step * batches(recipe)[1])
    if not isinstance(iteration, int) or iteration < 0:
        refuse(f"has invalid iteration ({iteration!r})")
    optimizer = folder / str(state.get("optimizer_state_file") or "")
    usable = (
        optimizer.is_file()
        and safetensors_tensors(optimizer, longest_header=None)
        and state.get("optimizer") in (None, _optimizer(recipe))
    )
    adapter = folder / str(state.get("adapter_file") or "adapters.safetensors")
    return ResumePoint(step, iteration, adapter.resolve(), optimizer.resolve() if usable else None)


def _schedule(recipe: ApplianceRecipe) -> tuple[dict[str, Any] | None, int]:
    """mlx-lm's ``lr_schedule`` for the recipe (None: a constant rate), and its warmup steps."""
    settings = recipe.trainer_settings
    steps = recipe.budget.steps
    name = settings.lr_scheduler_type or "linear"
    rate = settings.learning_rate
    warmup = math.ceil(steps * (settings.warmup_ratio or 0.0))
    if name == "constant" or (name == "constant_with_warmup" and not warmup):
        return None, 0
    decay = max(1, steps - warmup - 1) if warmup else steps
    schedule: dict[str, Any] = {"name": "linear_schedule", "arguments": [rate, 0.0, decay]}
    if name == "constant_with_warmup":
        schedule["arguments"] = [rate, rate, 1]
    elif name.startswith("cosine"):
        schedule = {"name": "cosine_decay", "arguments": [rate, decay, 0.0]}
    if warmup:
        schedule.update(warmup=warmup, warmup_init=0.0)
    return schedule, warmup


def _text_turns(turns: Any) -> list[dict[str, Any]] | None:
    """The turns when each is text (or a tool call or reasoning), else None."""
    if not isinstance(turns, list) or not turns:
        return None
    media = {"images", "image", "audio", "videos", "video"}
    for turn in turns:
        if not isinstance(turn, dict) or not isinstance(turn.get("role"), str) or not turn["role"]:
            return None
        content = turn.get("content")
        ok = isinstance(content, str) or (
            content is None and bool(turn.get("tool_calls") or turn.get("reasoning_content"))
        )
        if media & turn.keys() or not ok:
            return None
    return turns


def lora_row(row: dict[str, Any], shape: str, kind: str) -> dict[str, Any] | None:
    """A DPO, ORPO or GRPO row as the child reads it; None when mlx-lm-lora cannot train on it."""
    row = conversational(row, shape)
    prompt = _text_turns(row.get("prompt"))
    if prompt is None:
        return None
    if shape == "prompt-only" or kind == "grpo":
        system = prompt[0].get("content") or "" if prompt[0]["role"] == "system" else None
        asked = prompt if system is None else prompt[1:]
        if (
            row.get("tools")
            or [t["role"] for t in asked] != ["user"]
            or not isinstance(asked[0].get("content"), str)
        ):
            return None
        return {"prompt": asked[0]["content"], "system": system or "", "answer": "", "type": row}
    chosen = _text_turns(row.get("chosen"))
    rejected = _text_turns(row.get("rejected"))
    if chosen is None or rejected is None:
        return None
    kept = {key: row[key] for key in ("tools", "preference_score") if row.get(key) is not None}
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected, **kept}


def _write_rows(recipe: ApplianceRecipe, splits: Mapping[str, Validated], data: Path) -> None:
    kind = recipe.transform.kind
    written = None
    if kind == "sft" and splits["train"].shape == "prompt-completion":
        from actuator.adapters.trl.appliance import _kept_as_written, _say_templated, as_written

        _say_templated(recipe)
        if _kept_as_written(recipe):
            written = functools.partial(as_written, recipe)

    def sft_row(row: dict[str, Any], shape: str) -> dict[str, Any]:
        texts = [row.get("prompt"), row.get("completion")]
        if written is not None and all(isinstance(text, str) for text in texts):
            return {"written": [written(texts[0]), texts[1]]}
        row = conversational(row, shape)
        if "completion" not in row:
            return row
        return {"messages": [*row["prompt"], *row["completion"]], "tools": row.get("tools")}

    for name, split in splits.items():
        rows = (
            sft_row(row, split.shape) if kind == "sft" else lora_row(row, split.shape, kind)
            for row in split.rows
        )
        atomic_write_jsonl(data / f"{name}.jsonl", rows)


def _trainer_config(
    recipe: ApplianceRecipe, *, base: Path, work: Path, start: ResumePoint, shape: str
) -> dict[str, Any]:
    """The configuration of ``mlx_lm.lora`` (SFT) or ``mlx_lm_lora.train`` (the rest)."""
    kind = recipe.transform.kind
    s = recipe.trainer_settings
    lora = recipe.lora
    size, accumulation = batches(recipe)
    iterations = max(0, recipe.budget.steps - start.step) * accumulation
    optimizer = _optimizer(recipe)
    options: dict[str, Any] = {}
    if optimizer != "adafactor":
        options["weight_decay"] = s.weight_decay or 0.0
    if optimizer == "adamw":
        options.update(betas=[0.9, 0.999], eps=1e-8, bias_correction=True)
    config: dict[str, Any] = {
        "model": str(base),
        "train": True,
        "test": False,
        "data": str(work / "data"),
        "adapter_path": str(work / "adapters"),
        "num_layers": -1,
        "lora_parameters": {"rank": lora.r, "scale": lora.alpha / lora.r, "dropout": lora.dropout},
        "batch_size": size,
        "iters": iterations,
        "learning_rate": s.learning_rate,
        "lr_schedule": _schedule(recipe)[0],
        "optimizer": optimizer,
        "optimizer_config": {optimizer: options},
        "grad_checkpoint": bool(s.gradient_checkpointing),
        "seed": recipe.run.seed,
        "save_every": s.save_steps * accumulation if s.save_steps else iterations + 1,
        "steps_per_report": 10 * accumulation,
        "steps_per_eval": 200 * accumulation,
        "val_batches": 25,
        "resume_adapter_file": None if start.adapter is None else str(start.adapter),
    }
    if kind == "sft":
        config.update(
            fine_tune_type="lora",
            max_seq_length=s.max_length,
            grad_accumulation_steps=accumulation,
            mask_prompt=shape == "prompt-completion"
            or (shape == "messages" and s.assistant_only_loss is not False),
        )
        return config
    config.update(
        train_type="lora",
        train_mode=kind,
        beta=s.beta,
        fuse=False,
        gradient_accumulation_steps=accumulation,
        seed=recipe.run.seed + start.step,  # its batch order cannot be continued, so draw a new one
    )
    if kind == "grpo":
        temperature = recipe.transform.temperature
        config.update(
            reward_functions=",".join(reward_names(str(recipe.transform.reward))),
            group_size=GRPO_GENERATIONS,
            temperature=1.0 if temperature is None else temperature,
            max_completion_length=s.max_length,
            grpo_loss_type="bnpo",
        )
    else:
        config["max_seq_length"] = s.max_length
    return config


def _run_trainer(
    plan: dict[str, Any], work: Path, metrics: Path, trainer: str, rows: int
) -> tuple[dict[str, Any], float]:
    """Train in a child process, writing ``metrics`` as it reports; its last report and seconds."""
    accumulation = plan["accumulation"]
    total = plan["max_steps"] * accumulation
    epoch = rows // plan["config"]["batch_size"]
    started = time.monotonic()
    left = TimeLeft(plan["iteration"])
    end: dict[str, Any] = {}

    nulls = dict.fromkeys(("loss", "learning_rate", "grad_norm", "tokens_per_second"))
    nulls |= dict.fromkeys(("memory_gib", "eval_loss", "reward"))

    def record(iterations: int, **values: Any) -> None:
        done = plan["iteration"] + iterations
        left.update(done)
        row = {
            "step": plan["step"] + iterations // accumulation,
            "max_steps": plan["max_steps"],
            "epoch": round(done / epoch, 4),
            "elapsed_s": round(time.monotonic() - started, 1),
            "eta_s": left.eta(done, total),
            **nulls,
            **values,
        }
        out.write(json.dumps(row) + "\n")

    def read(line: str) -> None:
        if not line.startswith('{"actuator_event"'):
            return
        said = json.loads(line)
        iterations = int(said["iteration"])
        if said["actuator_event"] == "val":
            record(iterations, eval_loss=said.get("val_loss"))
        elif said["actuator_event"] == "train":
            end["reported"] = iterations
            memory = said.get("peak_memory")
            loss = said.get("train_loss")
            if (
                isinstance(loss, (int, float))
                and not isinstance(loss, bool)
                and not math.isfinite(loss)
            ):
                end.setdefault(
                    "non_finite_loss", (plan["step"] + iterations // accumulation, float(loss))
                )
            record(
                iterations,
                loss=loss,
                learning_rate=said.get("learning_rate"),
                tokens_per_second=said.get("tokens_per_second"),
                memory_gib=None if memory is None else round(memory * 1e9 / _GIB, 2),
                reward=said.get("train_total_rewards_mean"),
            )
        else:
            end.update(said)

    plan_file = work / "plan.json"
    atomic_write_json(plan_file, plan)
    with metrics.open("a", encoding="utf-8", buffering=1) as out:
        doing = f"{trainer}'s training"
        run_module(__name__, plan_file, doing=doing, refusal=NOT_EXPORTED, on_line=read)
        if end["stopped"] and end.get("reported") != end["iteration"]:
            record(int(end["iteration"]))
    return end, time.monotonic() - started


def _readback(
    recipe: ApplianceRecipe,
    config: Mapping[str, Any],
    start: ResumePoint,
    end: Mapping[str, Any],
    **facts: Any,
) -> dict[str, Any]:
    """What was trained and how, for the run's receipt."""
    kind = recipe.transform.kind
    s = recipe.trainer_settings
    optimizer = config["optimizer"]
    accumulation = batches(recipe)[1]
    step = start.step + end["iteration"] // accumulation
    names = {"adamw": "AdamW", "sgd": "SGD", "adafactor": "Adafactor"}
    packages = ("mlx", "mlx-lm") if kind == "sft" else ("mlx", "mlx-lm", "mlx-lm-lora")
    readback = {
        "training_engine": "mlx",
        **facts,
        "versions": {package: version(package) for package in packages},
        "method": kind,
        "learning_rate": s.learning_rate,
        "lr_scheduler_type": s.lr_scheduler_type or "linear",
        "warmup_ratio": s.warmup_ratio or 0.0,
        "warmup_steps": _schedule(recipe)[1],
        "weight_decay": s.weight_decay or 0.0,
        "max_length": s.max_length,
        "per_device_train_batch_size": s.per_device_train_batch_size,
        "gradient_accumulation_steps": s.gradient_accumulation_steps,
        "steps": step,
        "max_steps": recipe.budget.steps,
        "iters": recipe.budget.steps * accumulation,
        "seed": recipe.run.seed,
        "optim": optimizer,
        "optimizer_class": f"mlx.optimizers.{names[optimizer]}",
        "gradient_checkpointing": bool(s.gradient_checkpointing),
        "save_steps": s.save_steps,
        "save_total_limit": s.save_total_limit if s.save_steps else None,
        "resume_from_checkpoint": s.resume_from_checkpoint,
        "stopped": {"by": "stop_request", "step": step} if end["stopped"] else None,
        "notes": mlx_key_notes(recipe),
        "device": "mps",
        "tokens_seen": None,
        "lora": {
            **{k: getattr(recipe.lora, k) for k in ("r", "alpha", "dropout", "targets")},
            "scale": recipe.lora.alpha / recipe.lora.r,
            "num_layers": -1,
        },
        "unmeasured": {
            "tokens_seen": "mlx-lm counts loss tokens rounded to hundreds"
            if kind == "sft"
            else "mlx-lm-lora prints no running token count"
        },
    }
    key = "mask_prompt" if kind == "sft" else "beta"
    readback[key] = config[key]
    if start.adapter is not None:
        readback["optimizer_state"] = end["optimizer"]
        if kind != "sft" and start.step:
            readback["batch_order"] = "reseeded"
    if kind == "grpo":
        readback["num_generations"] = GRPO_GENERATIONS
    return readback


def _non_finite_safetensors(path: Path, *, limit: int = 4) -> list[str]:
    """Return up to ``limit`` non-finite floating-point tensor names in a safetensors file."""
    import numpy as np

    header = read_safetensors_header(path)
    np_dtypes = {"F16": "<f2", "F32": "<f4", "F64": "<f8"}
    bad: list[str] = []
    with path.open("rb") as stream:
        for name, entry in header.tensors.items():
            if entry.end <= entry.begin:
                continue
            if entry.dtype not in np_dtypes and entry.dtype != "BF16":
                continue
            stream.seek(header.data_start + entry.begin)
            raw = stream.read(entry.end - entry.begin)
            if entry.dtype == "BF16":
                arr = np.frombuffer(raw, dtype="<u2")
                finite = bool(((arr & 0x7F80) != 0x7F80).all())
            else:
                arr = np.frombuffer(raw, dtype=np_dtypes[entry.dtype])
                finite = bool(np.isfinite(arr).all())
            if not finite:
                bad.append(f"{name} ({entry.dtype} in {path.name})")
                if len(bad) >= limit:
                    break
    return bad


def _verify_adapter_finite(
    adapters_dir: Path, *, non_finite_loss: tuple[int, float] | None = None
) -> None:
    """Refuse to export an MLX adapter after non-finite loss or non-finite adapter weights."""
    shards = safetensors_shards(Path(adapters_dir))[1]
    bad: list[str] = []
    for shard in shards:
        bad.extend(_non_finite_safetensors(shard, limit=4 - len(bad)))
        if len(bad) >= 4:
            break
    if bad:
        raise ActuatorRefusal(
            f"Training diverged (non-finite MLX adapter weights in {', '.join(bad[:4])}); "
            "stopped without exporting.",
            code="non_finite_weights",
            facts={"tensors": bad[:4]},
        )
    if non_finite_loss is not None:
        step, value = non_finite_loss
        raise ActuatorRefusal(
            f"Training diverged (non-finite loss {value!r} at step {step}); "
            "stopped without exporting.",
            code="non_finite_weights",
            facts={"step": step, "loss": str(value)},
        )


def train_to_artifact(recipe: ApplianceRecipe, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Train ``recipe`` with mlx-lm (SFT) or mlx-lm-lora (DPO, ORPO, GRPO) and export the result."""
    from actuator.adapters.trl.methods import pinned_snapshot, source_binding
    from actuator.recipes.pipeline import ADAPTER_DIR, SCORED_EXPORT
    from actuator.recipes.plan import resolve_auto_lr_recipe

    source = (recipe.original_sources.get("model") or {}).get("effective") or recipe.model
    asked = recipe
    recipe = resolve_auto_lr_recipe(recipe, gpus=1)
    reason = mlx_unavailable(recipe)
    if reason:
        raise ActuatorRefusal(f"{reason} Nothing was trained.")
    export = effective_mlx_export_mode(recipe)
    parts = split_parts(recipe.transform.dataset)
    if parts is None:
        raise ActuatorDefect(
            f"the mlx engine was started on {recipe.transform.dataset}, not a data-step split"
        )
    kind = recipe.transform.kind
    s = recipe.trainer_settings
    lora = recipe.lora
    size, accumulation = batches(recipe)
    splits = {"train": validate(parts["train"], kind)}
    if "dev" in parts:
        dev = validate(parts["dev"], kind)
        if len(dev.rows) >= size:
            splits["valid"] = dev
    model = pinned_snapshot(source, MLX_WEIGHTS)
    pinned, revision = _resolved_model_spec(recipe.model, model)
    start = resume_point(recipe, pinned)
    if revision is not None and not asked.original_sources:  # the receipt names the commit
        bound = {**source_binding(pinned, MLX_WEIGHTS), "declared": asked.model}
        asked._original_sources["model"] = bound
        if asked.tokenizer is None:
            asked._original_sources["tokenizer"] = bound
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = out_dir / (ADAPTER_DIR if export == "adapter" else SCORED_EXPORT)
    base = model
    quantization = None
    if is_prequantized_mlx_base(recipe.model):
        held = _config(str(model), read_hub=False) or {}
        quantization = held.get("quantization") or held.get("quantization_config")
    end: dict[str, Any] = {"iteration": 0, "stopped": False, "optimizer": "not_used"}
    seconds = 0.0
    with tempfile.TemporaryDirectory(prefix=f"actuator-{recipe.run.id}-mlx-") as scratch:
        work = Path(scratch)
        adapters = work / "adapters"
        adapters.mkdir()
        (work / "data").mkdir()
        _write_rows(recipe, splits, work / "data")
        finished = start.step >= recipe.budget.steps
        if recipe.quantization and quantization is None and not finished:
            base = work / "base-quantized"
            how = {"q_bits": AFFINE_BITS[recipe.quantization], "q_mode": "affine"}
            run_mlx_lm("convert", hf_path=model, mlx_path=base, quantize=True, **how)
            quantization = (read_json(base / "config.json") or {})["quantization"]
        config = _trainer_config(
            recipe, base=base, work=work, start=start, shape=splits["train"].shape
        )
        if finished and start.adapter is not None:
            shutil.copy2(start.adapter, adapters / "adapters.safetensors")
            shutil.copy2(start.adapter.with_name("adapter_config.json"), adapters)
        else:
            plan = {
                "kind": kind,
                "config": config,
                "model": pinned,
                "step": start.step,
                "iteration": start.iteration,
                "optimizer": None if start.optimizer is None else str(start.optimizer),
                "accumulation": accumulation,
                "max_steps": recipe.budget.steps,
                "checkpoints": str(out_dir / CHECKPOINTS_DIR) if s.save_steps else None,
                "keep": s.save_total_limit,
                "stop_file": str(out_dir / STOP_FILE),
                "enable_thinking": s.enable_thinking,
                "reward": str(recipe.transform.reward) if kind == "grpo" else None,
            }
            trainer = "mlx-lm" if kind == "sft" else "mlx-lm-lora"
            rows = len(splits["train"].rows)
            end, seconds = _run_trainer(plan, work, out_dir / "metrics.jsonl", trainer, rows)
        _verify_adapter_finite(adapters, non_finite_loss=end.get("non_finite_loss"))
        if export == "adapter":
            mlx_to_peft_adapter(
                adapters,
                model,
                artifact,
                base_model_id=pinned,
                lora_r=lora.r,
                lora_alpha=lora.alpha,
                lora_dropout=lora.dropout,
                spec=pinned,
            )
        else:
            with atomic_stage_dir(artifact) as staged:
                fuse_adapter(model, adapters, staged, spec=pinned)
    facts = {
        "export_mode": export,
        "base_model": pinned,
        "quantization": quantization,
        "train_runtime_s": round(seconds, 3),
        **({} if revision is None else {"base_model_revision": revision}),
    }
    return artifact, _readback(recipe, config, start, end, **facts)


def _rows(plan: Mapping[str, Any], name: str) -> list[dict[str, Any]]:
    path = Path(plan["config"]["data"]) / f"{name}.jsonl"
    return [json.loads(line) for line in iter_jsonl_lines(path)] if path.is_file() else []


def _sft_data(tok: Any, plan: Mapping[str, Any]) -> tuple[list[Any], list[Any], list[Any]]:
    limit = plan["config"]["max_seq_length"]
    size = plan["config"]["batch_size"]
    mask = plan["config"]["mask_prompt"]
    dropped = 0
    kept: dict[str, list[tuple[list[int], int]]] = {"train": [], "valid": []}
    for name, split in kept.items():
        for row in _rows(plan, name):
            if "messages" not in row:
                prompt, answer = row.get("written") or ("", row["text"])
                before_ids = encode_raw(tok, prompt) if prompt else []
                ids = encode_raw(tok, prompt + answer)
                if tok.eos_token_id is not None and ids[-1:] != [tok.eos_token_id]:
                    ids.append(tok.eos_token_id)
                before = common_prefix(before_ids, ids) if mask else 0
            else:
                turns = row["messages"]
                chat = functools.partial(
                    render_chat,
                    tok,
                    tokenize=True,
                    thinking=plan["enable_thinking"],
                    tools=row.get("tools"),
                )
                ids = chat(turns, add_generation_prompt=False)
                if not mask or len(turns) < 2:
                    before = 0
                else:
                    ask = chat(turns[:-1], add_generation_prompt=turns[-1]["role"] == "assistant")
                    before = common_prefix(ask, ids)
            if min(len(ids), limit or len(ids)) > max(1, before):
                split.append((ids, before))
            elif name == "train":
                dropped += 1
    train, valid = kept.values()
    if not train:
        raise ActuatorRefusal(
            f"All {dropped} training examples had zero answer tokens within max_length={limit}."
        )
    if len(train) < size:
        raise ActuatorRefusal(
            f"Only {len(train)} examples kept answer tokens (< batch_size={size})."
        )
    return train, valid if len(valid) >= size else [], []


class _Tokenized(list):
    """Rows that are already tokens, for mlx-lm-lora's ``CacheDataset``."""

    def process(self, row: Any) -> Any:
        return row


def _preference_data(tok: Any, plan: Mapping[str, Any]) -> tuple[list[Any], list[Any], list[Any]]:
    limit = plan["config"]["max_seq_length"]
    splits = []
    for name in ("train", "valid"):
        rows = _rows(plan, name)
        thinking = plan["enable_thinking"]
        shows = any(
            t.get("reasoning_content")
            or any(m in (t.get("content") or "") for m in THINK_OPEN_MARKERS)
            for r in rows
            for t in (*r["chosen"], *r["rejected"])
        )
        if thinking is None and tok.has_thinking and not shows:
            thinking = False
        split = _Tokenized()
        for row in rows:
            chat = functools.partial(
                render_chat, tok, tokenize=True, thinking=thinking, tools=row.get("tools")
            )
            prompt = row["prompt"]
            chosen = chat(prompt + row["chosen"], add_generation_prompt=False)
            rejected = chat(prompt + row["rejected"], add_generation_prompt=False)
            said = [[turn.get("content") for turn in row[key]] for key in ("chosen", "rejected")]
            if chosen == rejected and row["chosen"] != row["rejected"] and said[0] == said[1]:
                raise ActuatorRefusal(
                    "Chat template dropped structured fields, collapsing chosen and rejected."
                )
            pair = truncate_preference_pair(chat(prompt), chosen, rejected, limit)
            if pair is not None:
                split.append(
                    {
                        "chosen": pair[0],
                        "rejected": pair[1],
                        "chosen_prompt_length": pair[2],
                        "rejected_prompt_length": pair[2],
                        "preference_score": float(row.get("preference_score", 1.0)),
                    }
                )
        splits.append(split)
    train, valid = splits
    if not train:
        raise ActuatorRefusal("Training set not found or empty for preference training.")
    return train, valid if len(valid) >= plan["config"]["batch_size"] else _Tokenized(), []


class _Training:
    """One training run in the child: the trainer's callback, and mlx-lm's loop with resume."""

    def __init__(self, plan: dict[str, Any]) -> None:
        self.plan = plan
        self.adapters = Path(plan["config"]["adapter_path"])
        self.shift = plan["step"]  # added to the optimizer's step count in the schedule
        self.optimizer: Any = None
        self.restored = "restarted"
        self.done = 0
        self.stopped = False

    def report(self, event: str, **values: Any) -> None:
        print(json.dumps({"actuator_event": event, **values}), flush=True)

    def _nums(self, info: Mapping[str, Any]) -> dict[str, float]:
        return {
            k: float(v) for k, v in info.items() if hasattr(v, "item") or isinstance(v, int | float)
        }

    def on_train_loss_report(self, info: dict[str, Any]) -> None:
        self.keep_checkpoints()
        self.report("train", **self._nums(info))

    def on_val_loss_report(self, info: dict[str, Any]) -> None:
        self.report("val", **self._nums(info))

    def keep_checkpoints(self) -> None:
        """Turn each numbered adapter file the trainer has saved into a checkpoint."""
        for saved in sorted(self.adapters.glob("[0-9]*_adapters.safetensors")):
            self.checkpoint(saved, int(saved.name.partition("_")[0]))
            saved.unlink()

    def checkpoint(self, adapter: Path, iterations: int) -> None:
        import mlx.core as mx
        from mlx.utils import tree_flatten

        plan = self.plan
        step = plan["step"] + iterations // plan["accumulation"]
        folder = Path(plan["checkpoints"])
        state = {
            "global_step": step,
            "max_steps": plan["max_steps"],
            "iteration": plan["iteration"] + iterations,
            "engine": "mlx",
            "method": plan["kind"],
            "adapter_file": "adapters.safetensors",
            "model": plan["model"],
            "optimizer": plan["config"]["optimizer"],
        }
        config = read_json(self.adapters / "adapter_config.json") or {}
        with atomic_stage_dir(folder / f"checkpoint-{step}") as staged:
            shutil.copy2(adapter, staged / "adapters.safetensors")
            atomic_write_json(staged / "adapter_config.json", {**config, "model": plan["model"]})
            if self.optimizer is not None:
                state["optimizer_state_file"] = "optimizer.safetensors"
                saved = dict(tree_flatten(self.optimizer.state))
                mx.save_safetensors(str(staged / "optimizer.safetensors"), saved)
            atomic_write_json(staged / "trainer_state.json", state)
        if plan["keep"]:
            kept = folder.glob("checkpoint-[0-9]*")
            for old in sorted(kept, key=lambda p: int(p.name.rpartition("-")[2]))[: -plan["keep"]]:
                shutil.rmtree(old, ignore_errors=True)

    def restore(self, model: Any, optimizer: Any) -> None:
        """Continue the checkpoint's optimizer, where it saved one that fits this model."""
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_unflatten

        weights = model.trainable_parameters()
        names = {name for name, _ in tree_flatten(weights)}
        wrong = sorted(names ^ mx.load(self.plan["config"]["resume_adapter_file"]).keys())
        if wrong:
            raise ActuatorRefusal(
                f"resume_from_checkpoint adapter mismatches model/LoRA ({', '.join(wrong[:4])})."
            )
        if self.plan["optimizer"] is None:
            return
        optimizer.init(weights)
        fresh = dict(tree_flatten(optimizer.state))
        saved = mx.load(self.plan["optimizer"])
        if {k: v.shape for k, v in saved.items()} != {k: v.shape for k, v in fresh.items()}:
            return
        saved["learning_rate"] = fresh["learning_rate"]
        optimizer.state = tree_unflatten(list(saved.items()))
        optimizer.init(weights)
        self.shift = max(0, self.plan["step"] - int(saved["step"].item()))
        self.restored = "restored"

    def batches(
        self,
        dataset: Any,
        batch_size: int,
        max_seq_length: int,
        loop: bool = False,
        seed: int | None = None,
        comm_group: Any = None,
    ) -> Iterator[Any]:
        """mlx-lm's batches in a fixed order, continued after the checkpoint's last one."""
        import mlx.core as mx
        import numpy as np
        from mlx_lm.tuner.trainer import iterate_batches

        order = np.random.get_state()
        drawn = iterate_batches(
            dataset,
            batch_size,
            max_seq_length,
            loop=loop,
            seed=self.plan["config"]["seed"],
            comm_group=comm_group,
        )
        try:
            for tokens, spans in itertools.islice(drawn, self.plan["iteration"] * loop, None):
                if loop and self.ends_here():
                    return
                # mlx-lm would also teach the padding token that follows each answer.
                yield tokens, mx.stack([spans[:, 0], mx.maximum(spans[:, 1] - 1, 1)], axis=1)
                self.done += loop
        finally:
            if not loop:  # an evaluation must not change the order of later epochs
                np.random.set_state(order)

    def ends_here(self) -> bool:
        self.keep_checkpoints()
        self.stopped = (
            self.done > 0
            and self.done % self.plan["accumulation"] == 0
            and Path(self.plan["stop_file"]).exists()
        )
        return self.stopped

    def train(self, *, model: Any, args: Any, optimizer: Any, **data: Any) -> None:
        from mlx_lm.tuner.trainer import train

        self.optimizer = optimizer
        if self.plan["config"]["resume_adapter_file"]:
            self.restore(model, optimizer)
        train(model=model, args=args, optimizer=optimizer, iterate_batches=self.batches, **data)
        self.keep_checkpoints()
        if self.stopped and self.plan["checkpoints"]:
            self.checkpoint(Path(args.adapter_file), self.done)


def _train(plan: dict[str, Any]) -> None:
    import mlx.core as mx

    run = _Training(plan)
    config = plan["config"]

    def rows(_args: Any, tokenizer: Any) -> Any:
        return (_sft_data if plan["kind"] == "sft" else _preference_data)(tokenizer, plan)

    def callbacks(*_args: Any, **_options: Any) -> _Training:
        return run

    if plan["kind"] == "sft":
        from mlx_lm import lora as trainer

        trainer.load_dataset = rows
        trainer.CacheDataset = list
        trainer.get_reporting_callbacks = callbacks
        trainer.train = run.train
    else:
        from mlx_lm_lora import train as trainer

        if plan["kind"] == "grpo":
            from mlx_lm_lora.trainer.grpo_reward_functions import register_reward_function

            for name, reward in grpo_rewards(plan["reward"]):
                register_reward_function(name)(reward)
        else:
            trainer.load_dataset = rows
        trainer.run = functools.partial(trainer.run, training_callback=run)
    build = trainer.build_schedule

    def schedule(asked: Any) -> Any:
        fn = build(asked)
        return lambda step: fn(step + run.shift)

    trainer.build_schedule = schedule
    if plan["kind"] == "sft":
        settings = {**trainer.CONFIG_DEFAULTS, **config}
        trainer.run(types.SimpleNamespace(**settings))
    else:
        mx.random.seed(config["seed"])  # mlx-lm-lora draws the adapter before it sets its seed
        trainer.main(config)
        run.keep_checkpoints()
    done = run.done if run.stopped else config["iters"]
    run.report("end", iteration=done, stopped=run.stopped, optimizer=run.restored)


def main() -> None:
    """Train a plan file, or run the ``mlx_lm`` command the arguments name."""
    if sys.argv[1].endswith(".json"):
        _train(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
        return
    from mlx_lm import cli

    cli.main()


if __name__ == "__main__":
    as_module(main)
