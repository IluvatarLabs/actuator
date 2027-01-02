"""Run a recipe in-process or across managed GPU/vLLM subprocesses."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from actuator.adapters.trl.unsloth import REPAIR, interpreter, standby
from actuator.audit.receipt import RECEIPT_FILENAME
from actuator.audit.spend import SPEND_LEDGER_PATH_ENV, active_spend_ledger, spend_scope
from actuator.cli._render import labelled, render_refusal
from actuator.cli.commands import EXIT_CRASH, EXIT_REFUSED, parser
from actuator.cli.commands.doctor import refuse_unavailable
from actuator.cli.live import progress
from actuator.data import rows
from actuator.errors import ActuatorRefusal, stalled_collective, write_refusal
from actuator.recipes import pipeline
from actuator.recipes.compat import sharing_for
from actuator.recipes.stages import PipelineRecipe
from actuator.runtime import _process as process, vllm_server as vllm
from actuator.runtime._process import ChildFailed, Foreground, run_group
from actuator.runtime.launch import fit
from actuator.runtime.vllm_server import VLLM_DEFAULT_HOST, VllmControl, build_vllm_serve_cmd

_LOG_TAIL = 4 << 20
_RECORDERS = ("TORCH_FR_BUFFER_SIZE", "TORCH_NCCL_TRACE_BUFFER_SIZE")
Plan = Callable[[Any], None]
_UNSLOTH_FIRST = (
    "import sys\n"
    "try:\n    import unsloth\n"
    "except Exception:\n    import traceback\n    traceback.print_exc()\n"
    "    print({failed!r}, file=sys.stderr)\n    sys.exit(3)\n"
    "from actuator.cli import main\nsys.exit(main())\n"
)


@dataclass
class _Stage:
    gpus: int
    offload: bool
    run_dir: Path
    log: Path | None
    log_start: int = 0
    config: Path | None = None
    server: str | None = None
    asleep: bool = False


def needs_processes(recipe: Any, gpus: int) -> bool:
    return (
        gpus > 1
        or vllm.serves(recipe)
        or recipe.trainer_settings.engine == "unsloth"
        or (recipe.eval.mode == "strict" and not pipeline.is_packed_gguf(recipe))
    )


def preflight(
    recipe: Any,
    gpus: int,
    *,
    offload: bool = False,
    runs: bool = True,
    read_hub: bool = True,
    log: Path | None = None,
    **asked: Any,
) -> tuple[Any, list[fit.Card], fit.Fitting | None]:
    with process.writes_to(log):
        fit.check_gpus(gpus)
        _, report = pipeline.validate_document(
            recipe, processes=gpus, offload=offload, read_hub=read_hub, **asked
        )
        if isinstance(recipe, PipelineRecipe):
            return report, [], None
        refuse_unavailable(recipe, runs=runs, read_hub=read_hub)
        cards = fit.cards_for(recipe, gpus)
    fitting = fit.judge(recipe, cards, gpus, offload=offload, read_hub=read_hub)
    print("".join(f"{n}\n" for n in fitting.notes), end="", flush=True)
    return report, cards, fitting


def dataset_download_notice(recipe: Any, *, plain: bool = True) -> str | None:
    ds = recipe.transform.dataset
    if not ds or rows.split_parts(ds) is not None or pipeline.local_dataset_path(ds) is not None:
        return None
    reading = f"{ds} (downloading and converting if needed) ..."
    return labelled("Reading", [reading])[0] if plain else f"Reading {reading}"


def relaunch(args: Any, recipe: Any, *, plan: Plan | None = None, apart: bool = False) -> int:
    gpus = args.gpus or 1
    process.ensure_persistent_compile_caches()
    plain = not args.verbose
    run_dir = pipeline.run_folder(args.out or recipe.report, args.new_run_id)
    with pipeline.using(run_dir), process.task_folder(recipe) as folder:
        if gpus == 1 and not vllm.serves(recipe):
            one = process.pin_one_card(plain=plain)
            if one:
                print(one, flush=True)
        _, cards, fitting = preflight(
            recipe, gpus, offload=args.fsdp_offload, log=Path(os.devnull) if plain else None
        )
        trial_env: dict[str, str] = {}
        if getattr(getattr(recipe, "transform", None), "external_agent", None) is not None:
            from actuator.adapters.trl.external_agent import agent_trial_env

            trial_env = agent_trial_env(recipe)
        notice = dataset_download_notice(recipe, plain=plain)
        if notice:
            print(notice, flush=True)
        held = pipeline.plan_held_out(recipe)
        if plan is not None:
            plan(held)
        with pipeline.scoped_env(**trial_env):
            if apart or needs_processes(recipe, gpus):
                return _in_processes(args, recipe, held, cards, fitting)
            pipeline.refuse_claimed(run_dir, overwrite=args.overwrite, recipe=recipe)
            args.claimed = run_dir
            before = tempfile.tempdir
            tempfile.tempdir = str(folder) if folder is not None else before
            try:
                with pipeline.scoped_env(**process.playing()):
                    return pipeline.run_pipeline(
                        recipe,
                        out_dir=run_dir,
                        overwrite=args.overwrite,
                        use_cache=not args.no_cache,
                        verbose=args.verbose,
                        held=held,
                    ).exit_code
            finally:
                tempfile.tempdir = before


def _in_processes(args: Any, recipe: Any, held: Any, cards: list[fit.Card], fitting: Any) -> int:
    plain = not args.verbose
    gpus = args.gpus or 1
    asleep = vllm.sleeps_on_one_card(recipe, cards, gpus)
    config = None
    if vllm.serves(recipe) and recipe.transform.kind != "mopd":
        config = vllm.server_config(recipe, asleep=asleep)
        vllm.refuse_taken(build_vllm_serve_cmd(config)[2])
    root = Path(args.out or recipe.report)
    run_dir = pipeline.claim_run_dir(
        root, new_run_id=args.new_run_id, overwrite=args.overwrite, recipe=recipe
    )
    args.claimed = run_dir
    log = run_dir / process.TRAINING_LOG if plain else None
    start = log.stat().st_size if log is not None and log.is_file() else 0
    stage = _Stage(gpus, args.fsdp_offload, run_dir, log, start, asleep=asleep)
    train_on = [c for c, _ in fitting.train_on]
    visible = {"CUDA_VISIBLE_DEVICES": ",".join(train_on)} if 0 < len(train_on) < len(cards) else {}
    with pipeline.scoped_env(**visible), spend_scope(recipe, run_dir):
        named = recipe.transform.dataset
        recipe, advisory = pipeline.write_held_out(recipe, held, run_dir, processes=gpus)
        pipeline._ADVISED[:] = [advisory]
        split = recipe.transform.dataset if recipe.transform.dataset != named else None
        if gpus > 1:
            stage.config = fitting.accelerate_config()
        try:
            if recipe.eval.mode == "none":
                (run_dir / pipeline.PHASES_FILE).write_text("", encoding="utf-8")
                said = (
                    labelled("Getting", ["the model (downloading it if needed) ..."])[0]
                    if plain
                    else None
                )
                with process.saying(said, log):
                    pipeline.download_phase(recipe, run_dir)
            else:
                msg = (
                    labelled(
                        "Original",
                        [
                            "getting its scores first, to compare yours against (downloading it if needed) ..."
                        ],
                    )[0]
                    if plain
                    else None
                )
                with process.saying(msg, log) as ending:
                    recipe = pipeline.measure_reference(
                        recipe, root, use_cache=not args.no_cache, verbose=args.verbose, log=log
                    )
                    if pipeline.reference_was_cached():
                        ending[0] = " already measured"
            code = _train(args, recipe, stage, split, cards, config)
            if code:
                return code
            if plain and recipe.eval.mode != "none":
                print("Measuring your model the same way ...", flush=True)
            with process.writes_to(log):
                return pipeline.after_training(recipe, run_dir, args, log=log)
        except ChildFailed as failed:
            return _crashed(failed.log, failed.ended, stage.log_start)
        finally:
            if not (run_dir / RECEIPT_FILENAME).is_file():
                process.discard_folder(run_dir / pipeline.SCORED_EXPORT)


def _train(
    args: Any, recipe: Any, stage: _Stage, split: str | None, cards: list[fit.Card], config: Any
) -> int:
    log = stage.log
    gpus = stage.gpus
    serving = stage.run_dir / process.TRAINING_LOG
    ending = (
        "the training ..."
        if gpus == 1
        else f"the training on {gpus} GPUs; this can take up to a minute ..."
    )
    said = bytearray() if log is None and gpus > 1 and os.name == "posix" else None
    shown = progress(
        stage.run_dir / pipeline.PROGRESS_FILE,
        out=sys.stdout,
        tty=sys.stdout.isatty(),
        plain=log is not None,
    )
    with (
        tempfile.TemporaryDirectory(prefix="actuator-stage-") as folder,
        contextlib.ExitStack() as stack,
    ):
        written = Path(folder) / "recipe.yaml"
        written.write_text(_as_yaml(recipe), encoding="utf-8")
        teachers = None
        if config is not None:
            stage.server = stack.enter_context(
                vllm.running(
                    config, cards[0 if stage.asleep else -1][0], asleep=stage.asleep, log=serving
                )
            )
        elif vllm.serves(recipe):
            stage.server, teachers = stack.enter_context(
                vllm.mopd_servers(recipe, cards, gpus, serving)
            )
        env = _environment(recipe, stage, split)
        if teachers is not None:
            env[process.TEACHER_SERVERS_ENV] = json.dumps(teachers, sort_keys=True)
        with log.open("ab") if log is not None else contextlib.nullcontext() as output:
            done = run_group(
                _command(args, recipe, stage, written),
                stdout=output,
                env=env,
                grace_s=process.STOP_GRACE,
                label="Training",
                session=gpus > 1,
                foreground=Foreground(
                    process.STOP_GRACE,
                    stopping=labelled("Stopping", [ending])[0],
                    tee=said,
                    waiting=shown,
                    keeps=pipeline.held_open(),
                ),
            )
        return _ended(done.returncode, stage, said)


def _command(args: Any, recipe: Any, stage: _Stage, written: Path) -> list[str]:
    python = sys.executable
    cmd = [python, "-m", "actuator.cli"]
    if recipe.trainer_settings.engine == "unsloth":
        python = interpreter() or sys.executable
        failed = (
            "actuator: Unsloth failed to import (the error above), so nothing was trained and "
            f"this run's verdict is unknown. To repair it, {REPAIR}; or train on Actuator's own "
            "engine (training.engine: actuator)."
        )
        cmd = [python, "-c", _UNSLOTH_FIRST.format(failed=failed)]
    if stage.gpus > 1:
        launcher = [
            python,
            "-m",
            "accelerate.commands.launch",
            "--num_processes",
            str(stage.gpus),
            "--config_file",
            str(stage.config),
        ]
        if recipe.trainer_settings.dtype:
            launcher += ["--mixed_precision", "no"]
        if stage.offload:
            launcher += ["--fsdp_offload_params", "true"]
        cmd = [*launcher, "--no_python", *cmd]
    return [
        *cmd,
        "run",
        str(written),
        "--out",
        str(args.out or recipe.report),
        *(("--new-run-id", args.new_run_id) if args.new_run_id else ()),
        *(("--overwrite",) if args.overwrite else ()),
        *(("--verbose",) if args.verbose else ()),
    ]


def _environment(recipe: Any, stage: _Stage, split: str | None) -> dict[str, str]:
    env = {**os.environ, **process.playing(), pipeline.TRAINING_STAGE_ENV: str(stage.run_dir)}
    ledger = active_spend_ledger()
    if ledger is not None and ledger.ledger_path:
        env[SPEND_LEDGER_PATH_ENV] = str(ledger.ledger_path)
    if recipe.original_sources:
        env[pipeline.ORIGINAL_SOURCES_ENV] = json.dumps(recipe.original_sources, sort_keys=True)
    if split:
        env[pipeline.SPLIT_ENV] = split
    if stage.log is not None:
        env.setdefault("PYTHONUNBUFFERED", "1")
    if stage.gpus > 1 and not any(n in env for n in _RECORDERS):
        env[_RECORDERS[0]] = "0"
    if recipe.trainer_settings.engine == "unsloth" and standby(recipe):
        env.setdefault("UNSLOTH_VLLM_STANDBY", "1")
    if sharing_for(recipe, gpus=stage.gpus) == "sleep":
        for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
            if name in env:
                env[name] = env[name].replace(
                    "expandable_segments:True", "expandable_segments:False"
                )
    if stage.server is not None:
        env |= {
            process.SERVER_ENV: stage.server,
            "VLLM_HOST_IP": VLLM_DEFAULT_HOST,
            **({process.SLEEP_MODE_ENV: "1"} if stage.asleep else {}),
        }
    return env


def _crashed(log: Path | None, what: str, since: int) -> int:
    if log is not None:
        vllm.show_tail(log, since)
        what += " (its output is above)"
    print(f"actuator: {what}, so this run's verdict is unknown.", file=sys.stderr)
    return EXIT_CRASH


def _ended(code: int, stage: _Stage, said: bytearray | None) -> int:
    log = stage.log
    if code == 0 or (code > 0 and stage.gpus == 1 and log is None):
        return code
    refused = stage.run_dir / pipeline.REFUSED_FILE
    if refused.is_file():
        print(
            "\n".join(render_refusal(ActuatorRefusal(refused.read_text(encoding="utf-8").strip()))),
            file=sys.stderr,
        )
        return EXIT_REFUSED
    if stage.gpus > 1:
        printed = bytes(said or b"") if log is None else log.read_bytes()[stage.log_start :]
        stalled = stalled_collective(
            printed[-_LOG_TAIL:].decode("utf-8", "replace"), None if log is None else str(log)
        )
        if stalled:
            refusal = ActuatorRefusal(stalled)
            print("\n".join(render_refusal(refusal)), file=sys.stderr)
            write_refusal(refusal)
            pipeline.write_run_refused(stage.run_dir, stalled)
            return EXIT_REFUSED
    what = (
        f"the training process was stopped by signal {-code}"
        if code < 0
        else (
            f"the run on {stage.gpus} GPUs ended with an error in one of its processes"
            if stage.gpus > 1
            else "training ended with an error"
        )
    )
    return _crashed(log, what, stage.log_start)


def _as_yaml(recipe: Any) -> str:
    declared = {role: found["declared"] for role, found in recipe.original_sources.items()}
    target = recipe.naming(declared) if declared else recipe
    return yaml.safe_dump(
        target.model_dump(mode="json", exclude_none=True, exclude_unset=True), sort_keys=False
    )


def run_training_step_with_launch(
    recipe: Any,
    out_dir: Path,
    *,
    gpus: int | None = None,
    shared_vllm_url: str | None = None,
    overwrite: bool = False,
) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = out / "step-recipe.yaml"
    written.write_text(_as_yaml(recipe), encoding="utf-8")
    args = parser.options("run", recipe=written, out=out, gpus=gpus or 1, overwrite=overwrite)
    extra: dict[str, str] = {}
    apart = False
    if shared_vllm_url:
        extra[process.SERVER_ENV] = VllmControl(shared_vllm_url).base_url
        extra["VLLM_HOST_IP"] = VLLM_DEFAULT_HOST
        if recipe.transform.execution_mode == "sleep_wake_1gpu":
            extra[process.SLEEP_MODE_ENV] = "1"
        cards = process.visible_gpus()
        apart = len(cards) >= 2
        if apart:
            train_on = cards[:-1][: args.gpus]
            if len(train_on) < args.gpus:
                print(
                    f"[actuator] Reserving 1 of {len(cards)} visible GPUs for the shared vLLM "
                    f"server; training on {len(train_on)} GPU(s) instead of {args.gpus}.",
                    file=sys.stderr,
                    flush=True,
                )
            extra["CUDA_VISIBLE_DEVICES"] = ",".join(c for c, _ in train_on)
            args.gpus = len(train_on)
    with pipeline.scoped_env(**extra):
        return relaunch(args, recipe, apart=bool(shared_vllm_url) and apart)
