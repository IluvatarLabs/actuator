"""Output-directory claiming, hardware/engine availability probes, and Ctrl-C/OOM/checkpoint recovery."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import re
import shutil
import signal
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from actuator.cli._render import explain_plain, labelled, render_plan
from actuator.cli.commands.parser import RECIPE_FILENAME
from actuator.data import rows
from actuator.errors import OUT_OF_MEMORY, ActuatorRefusal, as_refusal, install_command

_EXAMPLE_PREFIX = "example:"
_CHECKPOINT = re.compile(r"^checkpoint-(\d+)$")

PROCESSOR_NOTE = (
    "Training runs on the processor: Actuator found no supported GPU it can train on. It works "
    "but is slow, and it is not recommended for more than the built-in sample or the smallest "
    "model; for real training, use a computer with an NVIDIA graphics card, an Apple silicon Mac, "
    "or another supported GPU."
)
MAC_PROCESSOR_NOTE = (
    "On this Mac this recipe runs on the processor, not the Mac's graphics, because it names no "
    "device. It works but is slow, and it is not recommended for more than the built-in sample or "
    "the smallest model. To use the Mac's graphics, add `device: mps` and `dtype: float32` under "
    "`training:`, or use the Mac's own engine (`engine: mlx`) where the recipe allows it; "
    "`actuator train` chooses one of these by itself."
)


def claim_out(out: Path, *, numbered: bool) -> tuple[Path, bool]:
    if not numbered and out.exists():
        return out, False
    candidate = out
    number = 1
    while True:
        try:
            candidate.mkdir(parents=True)
            return candidate, True
        except FileExistsError:
            if not numbered:
                raise ActuatorRefusal(
                    (
                        f"--out {out} appeared while train was starting. Pass --overwrite or "
                        "a new --out. Nothing was written."
                    )
                ) from None
            number += 1
            candidate = out.with_name(f"{out.name}-{number}")


def discard_out(out: Path, *, created: bool) -> None:
    if created:
        shutil.rmtree(out, ignore_errors=True)
        return
    for child in out.iterdir() if out.is_dir() else ():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


def default_out(data: str) -> Path:
    if data.startswith("openenv:"):
        from actuator.adapters.trl.openenv import parse_openenv_spec

        with contextlib.suppress(ActuatorRefusal):
            return (
                Path("runs")
                / f"{parse_openenv_spec(data).run_name}-{time.strftime('%Y%m%d-%H%M%S')}"
            )
    cleaned = data
    for prefix in (_EXAMPLE_PREFIX, "env:", "vf:", "harbor:", "openenv:"):
        cleaned = cleaned.removeprefix(prefix)
    name = re.sub(r"[^\w.-]+", "-", Path(cleaned.rstrip("/")).stem) or "data"
    return Path("runs") / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"


def written_refusal(exc: ActuatorRefusal, prefix: str = "") -> ActuatorRefusal:
    return ActuatorRefusal(
        prefix + str(exc).replace("Nothing was run.", "Nothing was written."),
        code=exc.code,
        facts=exc.facts,
        remedies=exc.remedies,
    )


def processor_note(recipe: Any) -> list[str]:
    from actuator.recipes import hardware

    settings = getattr(recipe, "trainer_settings", None)
    device = getattr(settings, "device", None)
    if getattr(settings, "engine", None) in ("mlx", "unsloth") or device in ("mps", "cuda", "xpu"):
        return []
    kind = hardware.detect().kind
    if kind == "cpu":
        return [] if hardware.other_gpu_accelerator() else [PROCESSOR_NOTE]
    if kind == "mps" and device is None:
        return [MAC_PROCESSOR_NOTE]
    return []


def unsloth_unavailable() -> str | None:
    from actuator import engine
    from actuator.adapters.trl.unsloth import REPAIR

    if engine.machine() != "cuda":
        return (
            "the unsloth engine trains on an NVIDIA GPU, and this computer has none: train "
            "on Actuator's own engine (training.engine: actuator)"
        )
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        return (
            f"the trl extra is not installed here: {install_command('trl')}; Unsloth then "
            f"trains in an environment of its own: {REPAIR}"
        )
    from actuator.adapters.trl.unsloth import unsloth_unavailable as _check

    return _check()


def vllm_unavailable() -> str | None:
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        return f"the trl extra is not installed here: {install_command('trl', 'rl')}"
    from actuator.adapters.trl.methods import vllm_unavailable as _check

    return _check()


def mps_available() -> bool | None:
    if importlib.util.find_spec("torch") is None:
        return None
    from actuator.adapters.inference.chat import mps_available as _check

    return _check()


def cuda_levers_unavailable(
    *, liger: bool, bitsandbytes: bool, model: str, padding_free: bool = False, **shared: Any
) -> str | None:
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        return f"the trl extra is not installed here: {install_command('cuda')}"
    from actuator.adapters.trl.appliance import cuda_levers_unavailable as _check

    return _check(
        liger=liger, bitsandbytes=bitsandbytes, model=model, padding_free=padding_free, **shared
    )


def refuse_unavailable(recipe: Any, *, runs: bool = True, read_hub: bool = True) -> None:
    from actuator.recipes import named as named_mod

    engine = getattr(getattr(recipe, "trainer_settings", None), "engine", None)
    kind = getattr(getattr(recipe, "transform", None), "kind", None)
    try:
        if kind in ("embed", "rerank"):
            if runs:
                from actuator.adapters.embed import refuse_unavailable_embed

                refuse_unavailable_embed(recipe)
            return
        if kind in ("decision", "router", "cartridge", "reward_head"):
            if runs:
                from actuator.adapters.specialist import refuse_unavailable_specialist

                refuse_unavailable_specialist(recipe)
            return
        if engine == "mlx":
            from actuator.adapters.mlx import mlx_missing, mlx_unavailable

            problem = (
                mlx_unavailable(recipe) if read_hub else mlx_unavailable(recipe, read_hub=False)
            )
            if (problem) is not None:
                raise mlx_missing(recipe) or ActuatorRefusal(problem)
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
            if engine == "mlx" or not runs:
                return
            from actuator.engine import refusal

            raise refusal(engine)
        from actuator.adapters.trl.appliance import refuse_unavailable as _refuse

        _refuse(recipe) if read_hub else _refuse(recipe, read_hub=False)
    except ActuatorRefusal as exc:
        text = str(exc)
        record = getattr(recipe, "named_recipes", None)
        names, typed = ((), {}) if record is None else (record.names, record.overrides)
        sources = [
            f"named recipe {n} (--{n})" for n in names if any(k in text for k in named_mod.read(n))
        ]
        sources += [named_mod.flag(k) for k in typed if k in text]
        prefix = (
            f"{' and '.join(sources)} {'sets' if len(sources) == 1 else 'set'} what follows: "
            if sources
            else ""
        )
        raise written_refusal(exc, prefix) from None


def apply_pipeline_reflection_overrides(
    recipe: Any, reflection_model: str | None, reflection_api_base: str | None
) -> Any:
    refl_m = (
        str(reflection_model).strip()
        if reflection_model and str(reflection_model).strip()
        else None
    )
    refl_b = (
        str(reflection_api_base).strip()
        if reflection_api_base and str(reflection_api_base).strip()
        else None
    )
    if not refl_m and not refl_b:
        return recipe
    updated_steps = []
    changed = False
    for step in recipe.steps:
        if step.kind in ("harness_refine", "coopt", "trace_repair", "skillopt_sleep"):
            cfg = dict(step.config)
            if refl_m:
                cfg["reflection_model"] = refl_m
                if not refl_b:
                    cfg.pop("reflection_api_base", None)
            if refl_b:
                cfg["reflection_api_base"] = refl_b
            updated_steps.append(step.model_copy(update={"config": cfg}))
            changed = True
        else:
            updated_steps.append(step)
    return recipe.model_copy(update={"steps": tuple(updated_steps)}) if changed else recipe


def plan_lines(
    recipe: Any,
    folder: Path,
    data: str | None,
    gpus: int,
    notes: Sequence[str] = (),
    *,
    held: Any = None,
) -> list[str]:
    from actuator.recipes import hardware

    dataset = getattr(getattr(recipe, "transform", None), "dataset", None)
    environment = getattr(getattr(recipe, "transform", None), "environment", None)
    settings = getattr(recipe, "trainer_settings", None)
    split = None
    notes = list(notes)
    if (
        dataset
        and rows.split_parts(dataset) is not None
        and (rec := Path(dataset).expanduser().parent / "split.json").is_file()
    ):
        split = json.loads(rec.read_text(encoding="utf-8"))
    else:
        if held is not None:
            counts = held.counts()
            if counts is not None:
                split = {
                    "source": {"path": held.source},
                    "rows": counts["rows"],
                    "shape": held.rows.shape,
                    "unseen": held.parts["unseen"],
                    **({"dev": held.parts["dev"]} if held.parts.get("dev") else {}),
                    "copies_set_aside": counts["copies_set_aside"],
                }
    if held is not None and held.advisory:
        notes.append(held.advisory)
    if split:
        copies = split.get("copies_set_aside")
        if copies:
            notes.append(
                (
                    f"{copies:,} repeated example{'s are' if copies != 1 else ' is'} set aside, "
                    "so each held-back example is judged once and none of them is trained on"
                )
            )
    if hasattr(recipe, "transform"):
        from actuator.recipes import pipeline

        notes += pipeline.pre_flight_notes(recipe, held)
        notes += pipeline.outside_calls(recipe, held)
    if getattr(settings, "engine", None) == "mlx" or getattr(settings, "device", None) == "mps":
        where = "this Mac"
    elif getattr(settings, "device", None) == "cpu" or hardware.detect().kind != "cuda":
        where = "this computer's processor (CPU)"
        notes += processor_note(recipe)
    else:
        from actuator.cli import launch

        where = ("an NVIDIA GPU" if gpus == 1 else f"{gpus} NVIDIA GPUs") + (
            ", and another for vLLM's server" if launch._serves(recipe) else ""
        )
    name = data or (split["source"]["path"] if split else str(environment or dataset))
    return render_plan(
        recipe, folder=folder, data=name, split=split, where=where, notes=notes, gpus=gpus
    )


def _checkpoints(folder: Path) -> Iterator[tuple[Path, str | None]]:
    from actuator.recipes.pipeline import checkpoint_problem

    found = [
        (int(m.group(1)), c)
        for c in (folder.iterdir() if folder.is_dir() else ())
        if (m := _CHECKPOINT.match(c.name)) and c.is_dir()
    ]
    for _, child in sorted(found, reverse=True):
        yield child, checkpoint_problem(child)


def _last_checkpoint(folder: Path) -> Path | None:
    return next((c for c, prob in _checkpoints(folder) if prob is None), None)


def _passed_over(folder: Path, kept: Path | None) -> list[str]:
    passed = []
    for child, prob in _checkpoints(folder):
        if child == kept:
            break
        if prob is not None:
            passed.append(f"{child.name}: {prob}")
    return passed


def _processes_of(checkpoint: Path) -> int:
    from actuator.recipes.pipeline import is_fsdp_checkpoint, random_state_ranks

    ranks = random_state_ranks(checkpoint)
    if ranks:
        return max(ranks[-1] + 1, 2)
    return 2 if is_fsdp_checkpoint(checkpoint) else 1


def _resume_by_recipe(recipe: object, checkpoint: object) -> str:
    return (
        f"in {recipe}, under training:, set resume_from_checkpoint: {checkpoint} and run it "
        "with a new --out"
    )


def _offloaded(args: Any) -> str:
    return " --fsdp-offload" if getattr(args, "fsdp_offload", False) else ""


def _resumes_from(args: Any, folder: Path, checkpoint: Path) -> tuple[str, str]:
    at = checkpoint.name.split("-")[-1]
    offload = _offloaded(args)
    kept = f"{folder}, and its checkpoint at step {at}"
    if (folder / RECIPE_FILENAME).is_file():
        return kept, f"actuator resume {folder}{offload}   (trains on from step {at})"
    then = _resume_by_recipe(args.recipe, checkpoint.resolve())
    return kept, f"{then}{' and' if offload else ''}{offload} (it trains on from step {at})"


def _carries_on(args: Any, folder: Path, checkpoint: Path | None) -> tuple[str, str] | None:
    from actuator.cli import launch

    if checkpoint is not None:
        return _resumes_from(args, folder, checkpoint)
    if args.command != "resume":
        return None
    origin = _last_checkpoint(Path(args.run) / launch.CHECKPOINTS_DIR)
    if origin is None:
        return None
    at = origin.name.split("-")[-1]
    return (
        f"{folder}, with no checkpoint of its own; {args.run} keeps its checkpoint at step {at}",
        f"actuator resume {args.run}{_offloaded(args)}   (trains on from step {at})",
    )


def _training_began(phases: Path) -> bool:
    from actuator.data.jsonl import iter_jsonl_lines

    for line in iter_jsonl_lines(phases.read_text(encoding="utf-8")) if phases.is_file() else ():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("phase") == "train":
            return True
    return False


def stopped_account(args: Any) -> list[str]:
    import yaml
    from actuator.cli import launch
    from actuator.data.jsonl import iter_jsonl_lines
    from actuator.recipes.pipeline import (
        ADAPTER_DIR,
        PHASES_FILE,
        PROGRESS_FILE,
        RUN_ARTIFACTS,
        SCORED_EXPORT,
        TRAINED_FILE,
    )

    folder = getattr(args, "claimed", None)
    if folder is None or not folder.is_dir() or not any(folder.iterdir()):
        return [
            *labelled("Stopped", ["before training began; nothing was trained"]),
            *labelled("Next", ["the same command again"]),
        ]
    if (folder / "receipt.json").is_file():
        return labelled("Next", [explain_plain(folder)])
    last: dict[str, Any] = {}
    rows_file = folder / PROGRESS_FILE
    for line in (
        iter_jsonl_lines(rows_file.read_text(encoding="utf-8")) if rows_file.is_file() else ()
    ):
        with contextlib.suppress(ValueError):
            r = json.loads(line)
            if isinstance(r, dict) and isinstance(r.get("step"), int):
                last = r
    total = last.get("max_steps")
    step = f"step {last.get('step')}" + (f" of {total}" if isinstance(total, int) else "")
    checkpoint = _last_checkpoint(folder / launch.CHECKPOINTS_DIR)
    if (folder / "final-completions.json").is_file():
        what = "after training and measuring your model, before its result was written"
    elif any((folder / name).exists() for name in (TRAINED_FILE, ADAPTER_DIR, SCORED_EXPORT)):
        what = (
            f"after training{f' ({step})' if last else ''}, before your model was measured, "
            "so it was not judged"
        )
    elif last or checkpoint is not None:
        ckpt_step = f"step {checkpoint.name.split('-')[-1]}" if checkpoint is not None else ""
        what = (
            f"training after {step if last else ckpt_step}; your model was not measured or judged"
        )
    elif _training_began(folder / PHASES_FILE):
        what = "before training's first steps were counted; no model was saved"
    else:
        what = "before training began; no model was saved"
    carried = _carries_on(args, folder, checkpoint)
    if carried is not None:
        kept, then = carried
    else:
        written = folder / RECIPE_FILENAME
        if not written.is_file() and args.command == "run":
            written = Path(str(getattr(args, "recipe", "") or ""))
        try:
            doc = yaml.safe_load(written.read_text(encoding="utf-8")) if written.is_file() else {}
        except (OSError, yaml.YAMLError):
            doc = {}
        every = ((doc if isinstance(doc, dict) else {}).get("training") or {}).get("save_steps")
        if every:
            kept = (
                f"{folder}, but no checkpoint had been saved yet (it saves one every {every} steps)"
            )
        else:
            kept = (
                f"{folder}, but no checkpoint to resume from"
                f"{' (--save-steps N saves one every N steps)' if args.command == 'train' else ''}"
            )
        reusable = args.command == "run" and not any((folder / n).exists() for n in RUN_ARTIFACTS)
        then = (
            "the same command again"
            if reusable
            else "start over: the same command, with --overwrite or a new --out"
        )
    return [*labelled("Stopped", [what]), *labelled("Kept", [kept]), *labelled("Next", [then])]


def kept_after_out_of_memory(
    args: Any, exc: BaseException | None, *, stopped_cmds: tuple[str, ...]
) -> None:
    from actuator.cli import launch

    folder = getattr(args, "claimed", None)
    if (
        args.command not in stopped_cmds
        or launch.inside_launch()
        or not isinstance(folder, Path)
        or not folder.is_dir()
        or (folder / "receipt.json").is_file()
    ):
        return
    if exc is not None:
        refusal = as_refusal(exc)
        if refusal is None or refusal.code != "out_of_memory":
            return
        mac = refusal.facts.get("device") == "mps"
    else:
        from actuator.recipes.pipeline import REFUSED_FILE

        try:
            said = (folder / REFUSED_FILE).read_text(encoding="utf-8").strip()
        except OSError:
            return
        if said not in OUT_OF_MEMORY:
            return
        mac = said == OUT_OF_MEMORY[1]
    carried = _carries_on(args, folder, _last_checkpoint(folder / launch.CHECKPOINTS_DIR))
    if (carried) is None:
        return
    kept, then = carried
    free = (
        "of this Mac's memory is free (if other apps were using it)"
        if mac
        else "GPU memory is free (if something else was using it)"
    )
    less = (
        "a smaller model (--model)"
        if mac
        else "the low-memory recipe (--low-memory) or a smaller model (--model)"
    )
    for line in [
        *labelled("Kept", [kept]),
        *labelled(
            "Next",
            [
                f"{then}, once more {free}",
                f"if it runs out of memory again: train again with {less}, which starts over",
            ],
        ),
    ]:
        print(line, file=sys.stderr)


def end_by_ctrl_c() -> int:
    sys.stdout.flush()
    sys.stderr.flush()
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGINT)
    return 128 + signal.SIGINT


def resume_point(run: Path) -> Path:
    from actuator.cli import launch

    if not (run / RECIPE_FILENAME).is_file():
        last = _last_checkpoint(run / launch.CHECKPOINTS_DIR)
        own = (
            f" For a recipe of your own: {_resume_by_recipe('your recipe', last.resolve())}."
            if last is not None
            else ""
        )
        raise ActuatorRefusal(
            (
                f"{run} holds no {RECIPE_FILENAME}, so there is no recipe to resume: resume "
                f"reads the recipe `actuator train` writes into its run directory.{own} "
                "Nothing was run."
            )
        )
    if (run / "receipt.json").is_file():
        stopped_mid_seq = False
        try:
            rec_tr = (json.loads((run / "receipt.json").read_text(encoding="utf-8")) or {}).get(
                "training"
            )
            seq = rec_tr.get("sequential") if isinstance(rec_tr, dict) else None
            stopped_mid_seq = (
                isinstance(seq, dict)
                and seq.get("stopped_after_round") is not None
                and isinstance(rec_tr.get("steps"), int)
                and isinstance(rec_tr.get("max_steps"), int)
                and rec_tr["steps"] < rec_tr["max_steps"]
            )
        except (OSError, ValueError):
            stopped_mid_seq = False
        if not stopped_mid_seq:
            raise ActuatorRefusal(
                (
                    f"The run in {run} finished (its receipt is written), so there is nothing "
                    f"to resume: `actuator explain {run} --plain` says how it did. To train "
                    "longer, train again with more steps (--steps N). Nothing was run."
                )
            )
    saved = run / launch.CHECKPOINTS_DIR
    checkpoint = _last_checkpoint(saved)
    if checkpoint is None:
        torn = _passed_over(saved, None)
        detail = f": {'; '.join(torn)}" if torn else ""
        raise ActuatorRefusal(
            (
                f"{run} holds no checkpoint to resume from (none in {saved} was written in "
                f"full{detail}). Nothing was run."
            )
        )
    return checkpoint


def is_pipeline_run_dir(run: Path) -> bool:
    from actuator.recipes.pipeline import PIPELINE_RECIPE_FILE, PIPELINE_SCHEMA

    if any(
        (run / name).is_file()
        for name in (PIPELINE_RECIPE_FILE, "steps_pipeline.yaml", "pipeline_steps.json")
    ):
        return True
    rf = run / "receipt.json"
    if rf.is_file():
        try:
            doc = json.loads(rf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = {}
        if isinstance(doc, dict) and (
            doc.get("schema") == PIPELINE_SCHEMA or "pipeline_steps" in doc
        ):
            return True
    return any(run.glob("0*-*/stage_receipt.json"))


def pipeline_resume_point(run: Path) -> Path:
    from actuator.recipes.pipeline import PIPELINE_RECIPE_FILE
    from actuator.recipes.pipeline.runtime import pipeline_run_is_finished

    if pipeline_run_is_finished(run):
        raise ActuatorRefusal(
            (
                f"The pipeline in {run} already finished ({run / 'receipt.json'} is written), "
                "so there is nothing to resume. Nothing was run."
            )
        )
    for name in (PIPELINE_RECIPE_FILE, "steps_pipeline.yaml"):
        pf = run / name
        if pf.is_file():
            return pf
    raise ActuatorRefusal(
        (
            f"{run} holds no {PIPELINE_RECIPE_FILE}, so it cannot be resumed automatically. "
            f"Re-run the pipeline recipe with --out {run}."
        )
    )
