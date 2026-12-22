"""Single-process and subprocess-isolated training execution orchestration."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import types
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from actuator.audit.spend import SPEND_LEDGER_PATH_ENV, active_spend_ledger, spend_scope
from actuator.cli._render import labelled, render_refusal
from actuator.cli.launch.fit import (
    _accelerate_config,
    _disable_expandable_segments_in_env,
    _refuse_before_spending,
    _resolve_launch_vllm_weight_sharing,
    check,
    check_before_download,
    check_gpus,
)
from actuator.cli.launch.process import (
    _RUN_IDS,
    RECORDER_SIZE,
    SERVER_ENV,
    SLEEP_MODE_ENV,
    TEACHER_SERVERS_ENV,
    TRAINING_LOG,
    UNSLOTH_FIRST,
    VLLM_HOST,
    VLLM_PORT,
    _call,
    _crashed,
    _discard_scored,
    _ensure_sigterm_unwinds,
    _last_lines,
    _stalled,
    after_playing,
    ensure_persistent_compile_caches,
    has_harness,
    pin_one_card,
    playing,
    remove_task_containers,
    report_dir,
    saying,
    task_folder,
    visible_gpus,
    writes_to,
)
from actuator.cli.launch.vllm import (
    _mopd_managed_teachers,
    _mopd_servers,
    _normalize_vllm_root_url,
    _refuse_taken_port,
    _resolve_vllm_port,
    _serves,
    _uses_sleep_wake_1gpu,
    _vllm_server,
    plan_mopd_gpu_partition,
)
from actuator.errors import ActuatorRefusal, stalled_collective, write_refusal


def _eval_mode_of(recipe: Any, args: Any = None) -> str:
    if args is not None:
        if getattr(args, "no_eval", False):
            return "none"
        if getattr(args, "verify_export", False):
            return "strict"
        explicit = getattr(args, "eval_mode", None)
        if explicit in ("fast", "strict", "none"):
            return str(explicit)
    return (
        str(recipe_mode)
        if (recipe_mode := getattr(recipe, "eval_mode", None)) in ("fast", "strict", "none")
        else "fast"
    )


def needs_subprocess(recipe: Any, args: Any) -> bool:
    if bool(getattr(args, "force_subprocess", False)):
        return True
    gpus = 1 if (raw_g := getattr(args, "gpus", None)) is None else raw_g
    if gpus >= 2 or _serves(recipe):
        return True
    if getattr(getattr(recipe, "trainer_settings", None), "engine", None) == "unsloth":
        return True
    from actuator.recipes.schema import is_gguf_source

    if (
        is_gguf_source(getattr(recipe, "model", None), getattr(recipe, "gguf_file", None))
        and getattr(getattr(recipe, "trainer_settings", None), "gguf_packed", "auto") is not False
    ):
        return False
    return _eval_mode_of(recipe, args) == "strict"


def _pipeline_runner() -> Any:
    try:
        from actuator.recipes.pipeline import run_pipeline

        return run_pipeline
    except ImportError:
        return None


def _result_exit_code(result: Any) -> int:
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK

    if isinstance(result, int):
        return result
    code = getattr(result, "exit_code", None)
    if isinstance(code, int):
        return code
    if getattr(result, "blocked", False):
        return EXIT_BLOCKED
    gate = getattr(result, "ship_gate", None) or getattr(result, "verdict", None)
    if (isinstance(gate, dict) and gate.get("blocks_export")) or getattr(
        gate, "blocks_export", False
    ):
        return EXIT_BLOCKED
    return EXIT_OK


def _canary_suites(recipe: Any, args: Any) -> tuple[str, ...]:
    from actuator.eval.spec import normalize_canary_suites

    asked = getattr(args, "canary", None)
    return normalize_canary_suites(asked if asked else getattr(recipe, "canary", False))


def _plan_run(args: Any) -> None:
    hook = getattr(args, "plan_run", None)
    if hook is not None and not hasattr(args, "held_out"):
        hook()


def _run_single_process(args: Any, recipe: Any) -> int:
    plain = not getattr(args, "verbose", False)
    raw_gpus = getattr(args, "gpus", None)
    gpus = 1 if raw_gpus is None else raw_gpus
    offload = bool(getattr(args, "fsdp_offload", False))
    check_gpus(raw_gpus, fsdp_offload=offload)
    pinned = pin_one_card(plain=plain)
    if pinned:
        print(pinned, flush=True)
    with writes_to(Path(os.devnull) if plain else None):
        cards = check(recipe, gpus, fsdp_offload=offload, check_fit=False)
        check_before_download(
            recipe, cards, gpus, offload=offload, eval_mode=_eval_mode_of(recipe, args)
        )
        _refuse_before_spending(recipe, args)
    _plan_run(args)
    run_dir = report_dir(args, recipe)
    overwrite = bool(getattr(args, "overwrite", False))
    eval_mode = _eval_mode_of(recipe, args)
    strict_gate = (
        True if getattr(args, "strict_gate", False) else bool(getattr(recipe, "strict_gate", False))
    )
    canary_suites = _canary_suites(recipe, args)
    canary: bool | str | None = (
        (True if canary_suites == ("general",) else ",".join(canary_suites))
        if canary_suites
        else None
    )
    judge = getattr(args, "judge", None) or getattr(recipe, "judge", None)
    if not bool(getattr(args, "dry_run", False)):
        from actuator.recipes.pipeline import refuse_claimed

        refuse_claimed(run_dir, overwrite=overwrite)
        args.claimed = run_dir
    runner = _pipeline_runner()
    if runner is not None:
        result = runner(
            recipe,
            out_dir=run_dir,
            overwrite=overwrite,
            dry_run=bool(getattr(args, "dry_run", False)),
            eval_mode=eval_mode,
            strict_gate=strict_gate,
            export_mode=getattr(args, "export_mode", None),
            canary=canary,
            judge=judge,
            **({"held": args.held_out} if hasattr(args, "held_out") else {}),
        )
        return _result_exit_code(result)
    from actuator.recipes.pipeline import run_recipe

    return run_recipe(args)


@contextlib.contextmanager
def _playing_here(folder: Path | None) -> Iterator[None]:
    if folder is None:
        yield
        return
    ensure_persistent_compile_caches()
    saved_env = os.environ.get("TMPDIR")
    saved_dir = tempfile.tempdir
    os.environ["TMPDIR"] = tempfile.tempdir = str(folder)
    try:
        yield
    finally:
        if saved_env is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = saved_env
        tempfile.tempdir = saved_dir
        after_playing()


def _run_argv(args: Any, recipe: Any, *, recipe_path: Path | None = None) -> list[str]:
    argv = ["run", str(recipe_path or args.recipe), "--out", str(args.out or recipe.report)]
    if getattr(args, "new_run_id", None):
        argv += ["--new-run-id", args.new_run_id]
    for attr, flag in (("overwrite", "--overwrite"), ("verbose", "--verbose")):
        if getattr(args, attr, False):
            argv.append(flag)
    return argv


def _resolve_handoff_recipe(args: Any, recipe: Any, pipeline: Any) -> Any:
    if not hasattr(recipe, "model_copy"):
        return recipe
    updates: dict[str, Any] = {}
    em = _eval_mode_of(recipe, args)
    if em and em != getattr(recipe, "eval_mode", None):
        updates["eval_mode"] = em
    if getattr(args, "strict_gate", False) and not getattr(recipe, "strict_gate", False):
        updates["strict_gate"] = True
    for k in ("export_mode", "judge", "control"):
        val = getattr(args, k, None)
        if val is not None:
            updates[k] = val
    suites = _canary_suites(recipe, args)
    if suites and not getattr(recipe, "canary", False):
        updates["canary"] = True if suites == ("general",) else ",".join(suites)
    if (
        getattr(args, "safety_audit", False)
        or getattr(args, "safety_canary", False)
        or getattr(args, "preserve_safety", False)
    ):
        updates["safety_audit"] = True
    if getattr(args, "epistemic", False):
        updates["epistemic"] = True
    sar = getattr(args, "stop_after_round", None)
    if sar is not None:
        from actuator.recipes.schema import TrainingSettings

        tr_sec = getattr(recipe, "training", None)
        updates["training"] = (
            tr_sec.model_copy(update={"stop_after_round": int(sar)})
            if (tr_sec is not None and hasattr(tr_sec, "model_copy"))
            else TrainingSettings(stop_after_round=int(sar))
        )
    if updates:
        recipe = recipe.model_copy(update=updates)
    return pipeline.early_stopped(recipe) if getattr(args, "early_stop", False) else recipe


def _exit_code(
    code: int,
    run_dir: Path,
    gpus: int,
    log: Path | None = None,
    *,
    tail: str | None = None,
    since: int = 0,
    said: bytes | bytearray | None = None,
) -> int:
    from actuator.cli._main import EXIT_CRASH, EXIT_REFUSED
    from actuator.recipes.pipeline import REFUSED_FILE, write_run_refused

    def _read_refused() -> str:
        try:
            return (run_dir / REFUSED_FILE).read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    if log is not None and code != 0:
        refused = _read_refused()
        if refused:
            for line in render_refusal(ActuatorRefusal(refused)):
                print(line, file=sys.stderr)
            return EXIT_REFUSED
        if gpus > 1:
            stalled = _stalled(log, since)
            if stalled is not None:
                refusal = ActuatorRefusal(stalled)
                for line in render_refusal(refusal):
                    print(line, file=sys.stderr)
                write_refusal(refusal)
                write_run_refused(run_dir, str(refusal))
                return EXIT_REFUSED
        what = (
            f"the training process was stopped from outside it (signal {-code})"
            if code < 0
            else (
                "training ended with an error"
                if gpus == 1
                else f"the run on {gpus} GPUs ended with an error in one of its processes"
            )
        )
        return _crashed(log, what, tail)
    if code < 0:
        print(
            (
                f"actuator: the training process was stopped by signal {-code}, so this run's "
                "verdict is unknown."
            ),
            file=sys.stderr,
        )
        return EXIT_CRASH
    if gpus == 1 or code == 0:
        return code
    refused = _read_refused()
    if refused:
        print(f"error: {refused}", file=sys.stderr)
        return EXIT_REFUSED
    if said is not None:
        stalled = stalled_collective(bytes(said).decode("utf-8", "replace"))
        if stalled is not None:
            refusal = ActuatorRefusal(stalled)
            for line in render_refusal(refusal):
                print(line, file=sys.stderr)
            write_refusal(refusal)
            write_run_refused(run_dir, str(refusal))
            return EXIT_REFUSED
    print(
        (
            f"actuator: the run on {gpus} GPUs ended with an error in one of its processes, "
            "so its verdict is unknown; what they printed above says what happened."
        ),
        file=sys.stderr,
    )
    return EXIT_CRASH


def _build_stage_command(
    args: Any,
    recipe: Any,
    *,
    gpus: int,
    config: Path | None,
    offload: bool,
    recipe_path: Path | None = None,
) -> tuple[list[str], bool]:
    argv = _run_argv(args, recipe, recipe_path=recipe_path)
    unsloth = recipe.trainer_settings.engine == "unsloth"
    unsloth_py = sys.executable
    if unsloth:
        from actuator.adapters.trl.unsloth import interpreter as unsloth_interpreter

        unsloth_py = unsloth_interpreter() or sys.executable
    if gpus > 1:
        cmd = [
            unsloth_py if unsloth else sys.executable,
            "-m",
            "accelerate.commands.launch",
            "--num_processes",
            str(gpus),
            "--config_file",
            str(config),
        ]
        if recipe.trainer_settings.dtype is not None:
            cmd += ["--mixed_precision", "no"]
        if offload:
            cmd += ["--fsdp_offload_params", "true"]
        cmd += (
            ["--no_python", unsloth_py, "-c", UNSLOTH_FIRST, *argv]
            if unsloth
            else ["-m", "actuator.cli", *argv]
        )
        return cmd, unsloth
    return (
        [unsloth_py, "-c", UNSLOTH_FIRST, *argv]
        if unsloth
        else [sys.executable, "-m", "actuator.cli", *argv]
    ), unsloth


def _build_stage_env(
    recipe: Any,
    run_dir: Path,
    pipeline: Any,
    *,
    handed: Any,
    gpus: int,
    log: Path | None,
    unsloth: bool,
    server_url: str | None,
    sleep_mode: bool,
    spend_ledger: Any,
) -> dict[str, str]:
    orig = getattr(recipe, "original_sources", None)
    active = spend_ledger or active_spend_ledger()
    env = {
        **os.environ,
        **(
            {SPEND_LEDGER_PATH_ENV: str(active.ledger_path)}
            if (active is not None and active.ledger_path is not None)
            else {}
        ),
        getattr(pipeline, "TRAINING_STAGE_ENV", "ACTUATOR_TRAINING_STAGE"): str(run_dir),
        **(
            {
                getattr(pipeline, "ORIGINAL_SOURCES_ENV", "ACTUATOR_ORIGINAL_SOURCES"): json.dumps(
                    orig, sort_keys=True
                )
            }
            if orig
            else {}
        ),
        **playing(),
        **({pipeline.SPLIT_ENV: str(handed)} if handed else {}),
    }
    if log is not None:
        env.setdefault("PYTHONUNBUFFERED", "1")
    if gpus > 1 and not any(name in env for name in RECORDER_SIZE):
        env[RECORDER_SIZE[0]] = "0"
    if unsloth:
        from actuator.adapters.trl.unsloth import standby

        if standby(recipe):
            env.setdefault("UNSLOTH_VLLM_STANDBY", "1")
    if _resolve_launch_vllm_weight_sharing(recipe, gpus=gpus) == "sleep":
        _disable_expandable_segments_in_env(env)
    if server_url is not None:
        env[SERVER_ENV] = server_url
        env["VLLM_HOST_IP"] = VLLM_HOST
        if sleep_mode:
            env[SLEEP_MODE_ENV] = "1"
    return env


def _prepare_reference_or_download(
    args: Any,
    recipe: Any,
    run_dir: Path,
    target_root: Path,
    pipeline: Any,
    *,
    eval_mode: str,
    plain: bool,
    log: Path | None,
) -> tuple[Any, int | None]:
    if eval_mode != "none" and hasattr(pipeline, "measure_reference"):
        doing = "getting its scores first, to compare yours against (downloading it if needed) ..."
        try:
            with saying(labelled("Original", [doing])[0] if plain else None, log) as ending:
                recipe = pipeline.measure_reference(
                    recipe,
                    target_root,
                    use_cache=not getattr(args, "no_cache", False),
                    verbose=bool(getattr(args, "verbose", False)),
                    log=log,
                )
                if pipeline.reference_was_cached():
                    ending[0] = " already measured"
        except pipeline.ChildFailed as failed:
            return recipe, _crashed(failed.log, failed.ended)
        return recipe, None
    (run_dir / pipeline.PHASES_FILE).write_text("", encoding="utf-8")
    with saying(
        labelled("Getting", ["the model (downloading it if needed) ..."])[0] if plain else None, log
    ):
        pipeline.download_phase(recipe, run_dir)
    return recipe, None


def _relaunch(args: Any, recipe: Any) -> int:
    ensure_persistent_compile_caches()
    from actuator.audit.receipt import RECEIPT_FILENAME
    from actuator.cli._main import EXIT_OK
    from actuator.cli.live import progress
    from actuator.recipes import pipeline

    plain = not getattr(args, "verbose", False)
    raw_gpus = getattr(args, "gpus", None)
    offload = bool(getattr(args, "fsdp_offload", False))
    gpus = 1 if raw_gpus is None else raw_gpus
    eval_mode = _eval_mode_of(recipe, args)
    server = _serves(recipe)
    check_gpus(raw_gpus, fsdp_offload=offload)
    if (gpus == 1) and (not server):
        pinned = pin_one_card(plain=plain)
        if pinned:
            print(pinned, flush=True)
    with writes_to(Path(os.devnull) if plain else None):
        cards = check(recipe, gpus, fsdp_offload=offload, check_fit=False)
    check_before_download(recipe, cards, gpus, offload=offload, eval_mode=eval_mode)
    with writes_to(Path(os.devnull) if plain else None):
        _refuse_before_spending(recipe, args)
    _plan_run(args)

    is_mopd = getattr(getattr(recipe, "transform", None), "kind", None) == "mopd"
    sleep_mode = server and (not is_mopd) and _uses_sleep_wake_1gpu(recipe, cards, gpus)
    use_lora_server = server and (not is_mopd) and has_harness(recipe)
    server_port = (
        _resolve_vllm_port(recipe, enable_lora=use_lora_server, enable_sleep_mode=sleep_mode)
        if (server and not is_mopd)
        else VLLM_PORT
    )
    server_url = f"http://{VLLM_HOST}:{server_port}"
    if server and not is_mopd:
        _refuse_taken_port(server_url)
    train_on = (
        plan_mopd_gpu_partition(
            cards, trainer_gpus=gpus, teacher_ids=list(_mopd_managed_teachers(recipe))
        )["train_cards"]
        if (server and is_mopd)
        else (cards[:gpus] if sleep_mode else (cards[:-1] if server else cards))[:gpus]
    )
    if train_on and len(train_on) < len(cards):
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(c for c, _ in train_on)

    target_root = Path(args.out or recipe.report)
    if bool(getattr(args, "overwrite", False)):
        target_dir = target_root / (getattr(args, "new_run_id", None) or "")
        if target_dir.is_dir():
            for artifact in getattr(pipeline, "RUN_ARTIFACTS", ()):
                victim = target_dir / artifact
                _discard_scored(victim) if (
                    victim.is_dir() and not victim.is_symlink()
                ) else victim.unlink(missing_ok=True)
    run_dir = pipeline.claim_run_dir(target_root, new_run_id=getattr(args, "new_run_id", None))
    args.claimed = run_dir
    with spend_scope(recipe, run_dir) as spend_ledger:
        held = args.held_out if hasattr(args, "held_out") else pipeline.plan_held_out(recipe)
        named = recipe.transform.dataset
        recipe, advisory = pipeline.write_held_out(recipe, held, run_dir, processes=gpus)
        pipeline._ADVISED[:] = [advisory]
        handed = recipe.transform.dataset if recipe.transform.dataset != named else None
        (run_dir / getattr(pipeline, "REFUSED_FILE", "refused.txt")).unlink(missing_ok=True)
        log = run_dir / TRAINING_LOG if plain else None
        config = (
            _accelerate_config(recipe, train_on, offload=offload, plain=plain) if gpus > 1 else None
        )
        recipe, ref_err = _prepare_reference_or_download(
            args,
            _resolve_handoff_recipe(args, recipe, pipeline),
            run_dir,
            target_root,
            pipeline,
            eval_mode=eval_mode,
            plain=plain,
            log=log,
        )
        if ref_err is not None:
            return ref_err

        staged_recipe: Path | None = None
        if hasattr(recipe, "model_dump"):
            with tempfile.NamedTemporaryFile(
                mode="w",
                prefix=".resolved-recipe-",
                suffix=".yaml",
                dir=run_dir,
                delete=False,
                encoding="utf-8",
            ) as tf:
                staged_recipe = Path(tf.name)
            try:
                staged_recipe.write_text(
                    serialize_step_recipe_yaml(recipe, source=str(staged_recipe)), encoding="utf-8"
                )
            except BaseException:
                staged_recipe.unlink(missing_ok=True)
                raise
        command, unsloth = _build_stage_command(
            args, recipe, gpus=gpus, config=config, offload=offload, recipe_path=staged_recipe
        )
        env = _build_stage_env(
            recipe,
            run_dir,
            pipeline,
            handed=handed,
            gpus=gpus,
            log=log,
            unsloth=unsloth,
            server_url=server_url if (server and not is_mopd) else None,
            sleep_mode=sleep_mode,
            spend_ledger=spend_ledger,
        )
        around = (
            _vllm_server(
                recipe,
                (cards[0][0] if sleep_mode else cards[-1][0]),
                plain=plain,
                log=log,
                vllm_port=server_port,
                enable_lora=use_lora_server,
                enable_sleep_mode=sleep_mode,
            )
            if (server and not is_mopd)
            else None
        )
        shown = progress(
            run_dir / getattr(pipeline, "PROGRESS_FILE", "metrics.jsonl"),
            out=sys.stdout,
            tty=sys.stdout.isatty(),
            plain=plain,
        )
        stopping = labelled(
            "Stopping",
            [
                "the training ..."
                if gpus == 1
                else f"the training on {gpus} GPUs; this can take up to a minute ..."
            ],
        )[0]
        scored_export = getattr(pipeline, "SCORED_EXPORT", "export-native.scoring")
        since = log.stat().st_size if log is not None and log.is_file() else 0
        said = bytearray() if log is None and gpus > 1 and os.name == "posix" else None
        try:
            try:
                if server and is_mopd:
                    with (
                        _ensure_sigterm_unwinds(),
                        _mopd_servers(recipe, cards, gpus, plain=plain, log=log) as (s_url, t_urls),
                    ):
                        env[SERVER_ENV], env[TEACHER_SERVERS_ENV], env["VLLM_HOST_IP"] = (
                            s_url,
                            json.dumps(t_urls, sort_keys=True),
                            VLLM_HOST,
                        )
                        code = _call(
                            command,
                            env=env,
                            log=log,
                            alone=gpus > 1,
                            showing=shown,
                            stopping=stopping,
                            said=said,
                        )
                        tail = _last_lines(log) if log is not None and code != 0 else None
                else:
                    with around or contextlib.nullcontext():
                        code = _call(
                            command,
                            env=env,
                            log=log,
                            alone=gpus > 1,
                            showing=shown,
                            stopping=stopping,
                            said=said,
                        )
                        tail = _last_lines(log) if log is not None and code != 0 else None
            finally:
                after_playing()
            code = _exit_code(code, run_dir, gpus, log, tail=tail, since=since, said=said)
            if (code) != EXIT_OK:
                return code
            if hasattr(pipeline, "after_training"):
                if plain and eval_mode != "none":
                    print("Measuring your model the same way ...", flush=True)
                try:
                    with writes_to(log):
                        return pipeline.after_training(recipe, run_dir, args, log=log)
                except pipeline.ChildFailed as failed:
                    return _crashed(failed.log, failed.ended)
            return code
        finally:
            if staged_recipe is not None:
                staged_recipe.unlink(missing_ok=True)
            if not (run_dir / RECEIPT_FILENAME).is_file():
                _discard_scored(run_dir / scored_export)


def relaunch(args: Any, recipe: Any) -> int:
    ensure_persistent_compile_caches()
    with task_folder(recipe) as folder:
        if not needs_subprocess(recipe, args):
            extra_env = playing()
            prev_env = {k: os.environ.get(k) for k in extra_env}
            os.environ.update(extra_env)
            try:
                with _playing_here(folder):
                    return _run_single_process(args, recipe)
            finally:
                for key, old in prev_env.items():
                    os.environ.pop(key, None) if old is None else os.environ.__setitem__(key, old)
                if folder is None:
                    after_playing()
        return _relaunch(args, recipe)


def _restore_declared_sources(
    dumped: dict[str, Any], orig: Mapping[str, Mapping[str, Any]]
) -> None:
    def _decl(role: str) -> Any:
        return (orig.get(role) or {}).get("declared")

    m = _decl("model")
    if m is not None:
        dumped["model"] = m
    for role, target, key in (
        ("tokenizer", dumped, "tokenizer"),
        ("chat_template", dumped.get("training"), "chat_template"),
        ("teacher", dumped.get("transform"), "teacher_model"),
    ):
        if (isinstance(target, dict)) and (key in target):
            val = _decl(role)
            if val is not None:
                target[key] = val
    tr_d = dumped.get("transform")
    if isinstance(tr_d, dict):
        tm = tr_d.get("teacher_models")
        if isinstance(tm, dict):
            tm.update(
                {tid: val for tid in list(tm) if (val := _decl(f"teacher:{tid}")) is not None}
            )


def serialize_step_recipe_yaml(recipe: Any, *, source: str = "<step-recipe>") -> str:
    import yaml
    from actuator.recipes.schema import parse_recipe

    dumped = recipe.model_dump(mode="json", exclude_none=True, exclude_unset=True)
    dumped.pop("source", None)
    for fld in ("model", "report"):
        if fld not in dumped and getattr(recipe, fld, None) is not None:
            dumped[fld] = getattr(recipe, fld)
    if "run" not in dumped:
        run_obj = getattr(recipe, "run", None)
        if run_obj is not None:
            dumped["run"] = (
                run_obj.model_dump(mode="json", exclude_none=True)
                if hasattr(run_obj, "model_dump")
                else dict(run_obj)
            )
    if "transform" not in dumped:
        tr_obj = getattr(recipe, "transform", None)
        if tr_obj is not None:
            dumped["transform"] = (
                tr_obj.model_dump(mode="json", exclude_none=True, exclude_unset=True)
                if hasattr(tr_obj, "model_dump")
                else dict(tr_obj)
            )
    if "budget" not in dumped:
        b_obj = getattr(recipe, "budget", None)
        if b_obj is not None:
            dumped["budget"] = (
                b_obj.model_dump(mode="json", exclude_none=True)
                if hasattr(b_obj, "model_dump")
                else dict(b_obj)
            )
    orig = getattr(recipe, "original_sources", None)
    if orig:
        _restore_declared_sources(dumped, orig)
    budget_d = dumped.get("budget")
    if isinstance(budget_d, dict) and budget_d.get("epochs") is not None:
        budget_d.pop("steps", None)
    rendered = yaml.safe_dump(dumped, sort_keys=False)
    parse_recipe(yaml.safe_load(rendered), source=source)
    return rendered


def run_training_step_with_launch(
    recipe: Any,
    out_dir: Path,
    *,
    gpus: int | None = None,
    shared_vllm_url: str | None = None,
    overwrite: bool = False,
) -> int:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    recipe_file = out_path / "step-recipe.yaml"
    if hasattr(recipe, "model_dump"):
        recipe_file.write_text(
            serialize_step_recipe_yaml(recipe, source=str(recipe_file)), encoding="utf-8"
        )
    step_args = types.SimpleNamespace(
        recipe=str(recipe_file),
        out=str(out_path),
        gpus=gpus,
        force_subprocess=False,
        fsdp_offload=False,
        overwrite=bool(overwrite),
        dry_run=False,
        verbose=False,
        eval_mode=getattr(recipe, "eval_mode", "fast"),
        no_eval=False,
        verify_export=False,
        strict_gate=bool(getattr(recipe, "strict_gate", False)),
        export_mode=getattr(recipe, "export_mode", None)
        if "export_mode" in getattr(recipe, "model_fields_set", set())
        else None,
        canary=getattr(recipe, "canary", False),
        judge=getattr(recipe, "judge", None),
        new_run_id=None,
        no_cache=False,
    )
    watched = (
        SERVER_ENV,
        TEACHER_SERVERS_ENV,
        "CUDA_VISIBLE_DEVICES",
        SLEEP_MODE_ENV,
        "VLLM_HOST_IP",
    )
    prev_env = {k: os.environ.get(k) for k in watched}
    try:
        if shared_vllm_url:
            os.environ[SERVER_ENV], os.environ["VLLM_HOST_IP"] = (
                _normalize_vllm_root_url(shared_vllm_url),
                VLLM_HOST,
            )
            if (
                getattr(getattr(recipe, "transform", None), "execution_mode", None)
                == "sleep_wake_1gpu"
            ):
                os.environ[SLEEP_MODE_ENV] = "1"
            cards = visible_gpus()
            if len(cards) >= 2:
                requested = 1 if gpus is None else max(1, int(gpus))
                train_cards = cards[:-1][:requested]
                if train_cards:
                    if gpus is not None and len(train_cards) < requested:
                        print(
                            (
                                f"[actuator] Reserving 1 of {len(cards)} visible GPUs for the "
                                f"shared vLLM server; training on {len(train_cards)} GPU(s) "
                                f"instead of {requested}."
                            ),
                            file=sys.stderr,
                            flush=True,
                        )
                    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(c for c, _ in train_cards)
                    step_args.gpus = len(train_cards)
                    step_args.force_subprocess = True
        with task_folder(recipe) as folder:
            try:
                return int(relaunch(step_args, recipe))
            finally:
                if folder is not None:
                    remove_task_containers(folder, run_id=_RUN_IDS[-1] if _RUN_IDS else None)
    finally:
        for key, old in prev_env.items():
            os.environ.pop(key, None) if old is None else os.environ.__setitem__(key, old)
