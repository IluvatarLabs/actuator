"""Run folder claiming, safe overwrite rollback, checkpoint discovery, and resume/stop reporting."""

from __future__ import annotations

import contextlib
import itertools
import re
import shutil
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from actuator.adapters.trl.openenv import parse_openenv_spec
from actuator.cli._render import explain_plain, labelled
from actuator.cli.live import AGENT_ADDRESS_FILE
from actuator.errors import OUT_OF_MEMORY, ActuatorRefusal, last_refusal, refusal_record
from actuator.io.atomic import read_json
from actuator.io.checkpoints import checkpoint_problem
from actuator.io.logs import position, run_logs
from actuator.recipes import pipeline
from actuator.recipes.pipeline import (
    PHASES_FILE,
    PIPELINE_RECIPE_FILE,
    PIPELINE_SCHEMA,
    PROGRESS_FILE,
    REFUSED_FILE,
)
from actuator.recipes.pipeline.runtime import pipeline_run_is_finished
from actuator.runtime import launch

RECIPE_FILE = "recipe.yaml"
_KEPT = (*pipeline.RUN_ARTIFACTS, launch.CHECKPOINTS_DIR)
_BEFORE_TRAINING = (pipeline.BASELINE_MEASUREMENTS, AGENT_ADDRESS_FILE)
_OLD = ".before-overwrite"
_MOVING = ".overwriting"


def _empty(folder: Path, but: str = "") -> None:
    for child in folder.iterdir():
        if child.name == but:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


def _put_back(folder: Path) -> None:
    moving = folder / _MOVING
    if (folder / _OLD).is_dir():
        _empty(folder, but=_OLD)
        (folder / _OLD).rename(moving)
    for child in list(moving.iterdir()):
        child.rename(folder / child.name)
    moving.rmdir()


def _trained(folder: Path) -> bool:
    names = [n for n in _KEPT if n not in _BEFORE_TRAINING]
    found = (at / n for at in (folder, *folder.glob("steps/*")) for n in names)
    return any(p.stat().st_size if p.is_file() else p.is_dir() and any(p.iterdir()) for p in found)


def _drop_old(folder: Path, ended: threading.Event) -> None:
    while not _trained(folder) and not ended.wait(1.0):
        pass
    if _trained(folder):
        shutil.rmtree(folder / _OLD, ignore_errors=True)


@contextlib.contextmanager
def _replacing(folder: Path) -> Iterator[None]:
    moving = folder / _MOVING
    moving.mkdir()
    try:
        for child in list(folder.iterdir()):
            if child != moving:
                child.rename(moving / child.name)
        moving.rename(folder / _OLD)
    except BaseException:
        _put_back(folder)
        raise
    ended = threading.Event()
    watch = threading.Thread(target=_drop_old, args=(folder, ended), daemon=True)
    watch.start()
    try:
        yield
    finally:
        ended.set()
        watch.join()
        _drop_old(folder, ended)
        if (folder / _OLD).is_dir():
            print(
                "\n".join(
                    labelled(
                        "Before",
                        [
                            f"what {folder} held before is in {folder / _OLD}, as nothing was trained; "
                            "the next `actuator train` or `resume` with this --out puts it back first"
                        ],
                    )
                )
            )


def _claim(out: Path, overwrite: bool, reads: Mapping[str, Any]) -> bool:
    if not out.exists():
        out.mkdir(parents=True)
        return True
    if not out.is_dir():
        raise ActuatorRefusal(f"--out {out} is a file, not a directory. Nothing was written.")
    if (out / _OLD).is_dir() and _trained(out):
        shutil.rmtree(out / _OLD)
    elif (out / _OLD).is_dir() or (out / _MOVING).is_dir():
        _put_back(out)
        print(
            "\n".join(
                labelled(
                    "Before",
                    [
                        f"{out} holds what it held earlier again: the command that was to "
                        "replace it stopped before it trained"
                    ],
                )
            )
        )
    if any(out.iterdir()):
        if not overwrite:
            raise ActuatorRefusal(
                f"--out {out} already exists and is not empty. Pass --overwrite to replace what it "
                "holds, or give a new --out. Nothing was written."
            )
        pipeline.refuse_overwrite_input_overlap(out, reads)
    return False


@contextlib.contextmanager
def claimed(args: Any, default: Path, reads: Mapping[str, Any]) -> Iterator[Path]:
    """Claim ``--out`` (or a fresh unique folder) and roll back cleanly if nothing trains."""
    if args.out is None:
        for tried in itertools.count(1):
            folder = default if tried == 1 else default.with_name(f"{default.name}-{tried}")
            with contextlib.suppress(FileExistsError):
                folder.mkdir(parents=True)
                break
    else:
        folder = Path(args.out)
    with contextlib.ExitStack() as held:
        held.enter_context(pipeline.using(folder))
        created = args.out is None or _claim(folder, args.overwrite, reads)
        if any(folder.iterdir()):
            held.enter_context(_replacing(folder))
        args.claimed = folder
        args.created = created
        try:
            yield folder
        except launch.LoggedRefusal:
            raise
        except BaseException:
            give_up(args)
            raise


def give_up(args: Any) -> None:
    if args.created is None or _trained(args.claimed):
        return
    if (args.claimed / _OLD).is_dir():
        _put_back(args.claimed)
    elif any((args.claimed / name).exists() for name in _KEPT):
        return
    elif args.created:
        shutil.rmtree(args.claimed, ignore_errors=True)
    else:
        _empty(args.claimed)
    args.claimed = None
    args.created = None


def write_recipe(args: Any, text: str) -> Path:
    path = args.claimed / RECIPE_FILE
    path.write_text(text, encoding="utf-8")
    return path


def default_out(data: str) -> Path:
    name = re.sub(r"^(example|env|vf|harbor|openenv):", "", data)
    name = re.sub(r"[^\w.-]+", "-", Path(name.rstrip("/")).stem) or "data"
    if data.startswith("openenv:"):
        with contextlib.suppress(ActuatorRefusal):
            name = parse_openenv_spec(data).run_name
    return Path("runs") / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"


def last_checkpoint(run: Path) -> tuple[Path | None, list[str]]:
    found = {}
    for path in (run / launch.CHECKPOINTS_DIR).glob("checkpoint-*"):
        step = path.name.removeprefix("checkpoint-")
        if path.is_dir() and step.isdigit():
            found[int(step)] = path
    torn: list[str] = []
    for _, path in sorted(found.items(), reverse=True):
        problem = checkpoint_problem(path)
        if problem is None:
            return path, torn
        torn.append(f"{path.name}: {problem}")
    return None, torn


def step_of(checkpoint: Path) -> str:
    return checkpoint.name.rpartition("-")[2]


def _carries_on(args: Any, folder: Path) -> tuple[str, str] | None:
    off = " --fsdp-offload" if args.fsdp_offload else ""
    checkpoint, _ = last_checkpoint(folder)
    if checkpoint is not None:
        at = step_of(checkpoint)
        command = (
            f"actuator resume {folder}{off}   (it resumes from step {at})"
            if (folder / RECIPE_FILE).is_file()
            else f"set training.resume_from_checkpoint: {checkpoint.resolve()} in "
            f"{args.recipe}, then run it{off} with a new --out"
        )
        return f"{folder}, its checkpoint at step {at}", command
    if args.command != "resume":
        return None
    kept = last_checkpoint(Path(args.run))[0]
    if kept is None:
        return None
    at = step_of(kept)
    return (
        f"{folder} (no new checkpoint yet; {args.run} still keeps step {at})",
        f"actuator resume {args.run}{off}   (it resumes from step {at})",
    )


def stopped_account(args: Any) -> list[str]:
    folder = args.claimed
    if folder is None or not folder.is_dir() or not any(folder.iterdir()):
        return [
            *labelled("Stopped", ["before training began, so nothing was kept"]),
            *labelled("Next", ["run the same command again"]),
        ]
    if (folder / "receipt.json").is_file():
        return labelled("Next", [explain_plain(folder)])
    metrics, phases = run_logs(folder, PROGRESS_FILE, PHASES_FILE)
    at, total, _ = position(metrics)
    step = f"step {at}" + (f" of {total}" if total else "")
    checkpoint, _ = last_checkpoint(folder)
    models = (pipeline.TRAINED_FILE, pipeline.ADAPTER_DIR, pipeline.SCORED_EXPORT)
    if (folder / "final-completions.json").is_file():
        what = "after training and measuring, before the receipt was written"
    elif any((folder / n).exists() for n in models):
        what = f"after training{'' if at is None else f' ({step})'}, before the model was measured"
    elif at is not None or checkpoint is not None:
        reached = f"step {step_of(checkpoint)}" if at is None else step
        what = f"training, after {reached}; the model was not measured or judged"
    elif any(row.get("phase") == "train" for row in phases):
        what = "before the first training steps were counted, so no model was saved"
    else:
        what = "before training began"
    kept, then = _carries_on(args, folder) or (f"{folder}, with no checkpoint to resume from", "")
    if not then:
        empty = not any((folder / n).exists() for n in pipeline.RUN_ARTIFACTS)
        then = (
            "run the same command again"
            if args.command == "run" and empty
            else "start over with --overwrite or a new --out"
        )
    return [*labelled("Stopped", [what]), *labelled("Kept", [kept]), *labelled("Next", [then])]


def kept_after_out_of_memory(args: Any, exc: BaseException | None) -> None:
    folder = args.claimed
    if folder is None or not folder.is_dir() or (folder / "receipt.json").is_file():
        return
    ended = (last_refusal() if exc is None else refusal_record(exc)) or {}
    device = (ended.get("facts") or {}).get("device")
    with contextlib.suppress(OSError):
        said = (folder / REFUSED_FILE).read_text(encoding="utf-8").strip()
        if not ended and said in OUT_OF_MEMORY:
            ended = {"code": "out_of_memory"}
            device = "cuda" if said == OUT_OF_MEMORY[0] else "mps"
    carried = _carries_on(args, folder) if ended.get("code") == "out_of_memory" else None
    if carried is None:
        return
    kept, then = carried
    less = "a smaller --model" if device == "mps" else "--low-memory or a smaller --model"
    later = [f"{then}, once more memory is free", f"or start again with {less}"]
    print("\n".join((*labelled("Kept", [kept]), *labelled("Next", later))), file=sys.stderr)


def resume_point(run: Path) -> Path:
    if not (run / RECIPE_FILE).is_file():
        raise ActuatorRefusal(
            f"{run} holds no {RECIPE_FILE}, so there is no recipe to resume: resume reads the "
            "recipe `actuator train` writes into its run directory. For a recipe of your own, set "
            "training.resume_from_checkpoint in it and run it again. Nothing was run."
        )
    if (run / "receipt.json").is_file():
        training = (read_json(run / "receipt.json") or {}).get("training") or {}
        seq = training.get("sequential")
        steps = training.get("steps")
        planned = training.get("max_steps")
        between = (
            isinstance(seq, dict)
            and seq.get("stopped_after_round") is not None
            and type(steps) is int
            and type(planned) is int
            and steps < planned
        )
        if not between:
            raise ActuatorRefusal(
                f"The run in {run} finished (its receipt is written), so there is nothing to resume: "
                f"`actuator explain {run} --plain` says how it did. To train longer, train again with "
                "more steps (--steps N). Nothing was run."
            )
    checkpoint, torn = last_checkpoint(run)
    if checkpoint is None:
        why = f" ({'; '.join(torn)})" if torn else ""
        raise ActuatorRefusal(
            f"{run} kept no complete checkpoint to resume from{why}. Start it again, with a "
            "smaller training.save_steps to save one sooner. Nothing was run."
        )
    return checkpoint


def is_pipeline_run_dir(run: Path) -> bool:
    if any(
        (run / n).is_file()
        for n in (PIPELINE_RECIPE_FILE, "steps_pipeline.yaml", "pipeline_steps.json")
    ):
        return True
    receipt = read_json(run / "receipt.json") or {}
    return (
        receipt.get("schema") == PIPELINE_SCHEMA
        or "pipeline_steps" in receipt
        or any(run.glob("0*-*/stage_receipt.json"))
    )


def pipeline_resume_point(run: Path) -> Path:
    if pipeline_run_is_finished(run):
        raise ActuatorRefusal(
            f"The pipeline in {run} already finished (`actuator explain {run}` says how it went), "
            "so there is nothing to resume. Nothing was run."
        )
    for name in (PIPELINE_RECIPE_FILE, "steps_pipeline.yaml"):
        if (run / name).is_file():
            return run / name
    raise ActuatorRefusal(
        f"{run} holds no {PIPELINE_RECIPE_FILE}; run its recipe again with --out {run}. Nothing was run."
    )
