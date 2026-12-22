"""Paired agent harness evaluation (``actuator eval --harness`` & :func:`judge_in_harness`)."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, install_command

_HARNESS_OPTION_DEFAULTS: dict[str, Any] = {
    "k_attempts": 3,
    "effort_frontier": "off",
    "reasoning_effort": None,
    "llm_url": None,
    "harness_patch": None,
    "strict_gate": False,
    "bridge": None,
}


@dataclass(frozen=True)
class _HarnessEvalConfig:
    artifact: str
    against: str | None
    dataset: str | None
    harness: str
    out: str | Path | None
    k_attempts: int = 3
    effort_frontier: str = "off"
    reasoning_effort: str | None = None
    llm_url: str | None = None
    harness_patch: str | Path | None = None
    strict_gate: bool = False
    bridge: Any | None = None


def _resolve_harbor_dataset(spec: str) -> tuple[str, Path, list[Path]]:
    from actuator.adapters.trl.harbor_openenv import discover_harbor_tasks
    from actuator.harness.task_sets import split_internet_tasks

    raw = spec.strip()
    is_prefixed = raw.startswith("harbor:")
    target = raw[len("harbor:") :].strip() if is_prefixed else raw
    if not target:
        raise ActuatorRefusal(
            (
                "--eval harbor:<owner/repo> requires a dataset name or local directory after "
                "'harbor:'. Nothing was judged."
            )
        )
    local = Path(target).expanduser()
    if local.is_dir():
        folder = local.resolve()
        label = f"harbor:{local.resolve()}"
    elif is_prefixed:
        from actuator.data.rows import _fetch_tasks
        from actuator.recipes.pipeline import looks_like_local_dataset_path
        from actuator.recipes.schema import hub_source

        if looks_like_local_dataset_path(target):
            raise ActuatorRefusal(
                f"{spec}: local Harbor task directory {local} does not exist. Nothing was judged."
            )
        name, revision = hub_source(target)
        if len(name.split("/")) != 2 or not all(name.split("/")):
            raise ActuatorRefusal(
                (
                    f"{spec}: expected harbor:<owner/repo>[@revision] or a local Harbor task "
                    "directory. Nothing was judged."
                )
            )
        folder, _ = _fetch_tasks(spec, name, revision)
        label = f"harbor:{name}@{folder.name}"
    else:
        raise ActuatorRefusal(
            (
                f"{spec}: --harness evaluation requires --eval harbor:<owner/repo> or a local "
                "Harbor task directory containing task.toml folders. Nothing was judged."
            )
        )

    try:
        tasks = discover_harbor_tasks(folder)
    except OSError as exc:
        raise ActuatorRefusal(f"{spec}: could not inspect Harbor tasks in {folder}: {exc}") from exc
    if not tasks:
        raise ActuatorRefusal(
            (
                f"{spec}: no Harbor tasks (directories containing task.toml) found under "
                f"{folder}. Nothing was judged."
            )
        )
    offline, internet = split_internet_tasks(tasks)
    if not offline:
        raise ActuatorRefusal(
            f"{spec}: every one of its {len(tasks)} tasks declares that it needs the internet "
            f"(for example {internet[0][0]}: {internet[0][1]}), and harness trials run with no network. Nothing was judged."
        )
    if internet:
        name, reason = internet[0]
        print(
            f"Left out {len(internet)} of {len(tasks)} tasks that declare they need the internet "
            f"(for example {name}: {reason}): harness trials run with no network. Judging the other {len(offline)}.",
            file=sys.stderr,
        )
    return label, folder, offline


def _resolve_harness_candidate(artifact: str, *, base_model: str) -> tuple[str, Path | None]:
    from actuator.eval.cli import _resolve_artifact

    raw_path = Path(artifact).expanduser()
    if raw_path.is_dir():
        for root in (raw_path, raw_path / "bundle"):
            if (root / "bundle_manifest.json").is_file():
                adp = root / "adapter"
                patch = root / "harness_patch"
                return (str(adp) if adp.is_dir() else base_model), (
                    patch if patch.is_dir() else None
                )
        if (
            (raw_path / "patch_metadata.json").is_file() or (raw_path / "patch.diff").is_file()
        ) and not (
            (raw_path / "config.json").is_file() or (raw_path / "adapter_config.json").is_file()
        ):
            return base_model, raw_path
        patch = (
            raw_path / "harness_patch"
            if (raw_path / "harness_patch").is_dir()
            else (
                raw_path / "bundle" / "harness_patch"
                if (raw_path / "bundle" / "harness_patch").is_dir()
                else None
            )
        )
        return _resolve_artifact(artifact), patch
    return _resolve_artifact(artifact), None


def _build_harness_requests(
    task_dirs: list[Path],
    *,
    target: Any,
    model_name: str,
    llm_url: str,
    k_attempts: int,
    arm_prefix: str,
    harness_patch_dir: Path | None = None,
) -> list[Any]:
    from actuator.harness.contracts import RolloutRequest

    return [
        RolloutRequest(
            task_id=d.name,
            task_dir=d,
            harness=target,
            llm_url=llm_url,
            model_name=model_name,
            group_id=f"{arm_prefix}-{d.name}",
            attempt_idx=i,
            harness_patch_dir=harness_patch_dir,
            seed=i,
            capture_tokens=False,
        )
        for d in task_dirs
        for i in range(k_attempts)
    ]


def _eval_harness(args: argparse.Namespace, *, bridge: Any | None = None) -> int:
    from actuator.audit.narrate import plain_harness_verdict
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK

    evals = list(getattr(args, "evals", None) or ())
    if len(evals) > 1:
        raise ActuatorRefusal(
            (
                "With --harness, pass one --eval harbor:<owner/repo> (or local Harbor task "
                "directory) per invocation. Nothing was judged."
            )
        )
    k_raw = getattr(args, "k_attempts", None)
    report, gate, verdict_path, dataset_label = judge_in_harness(
        str(args.artifact),
        against=getattr(args, "against", None),
        dataset=evals[0] if evals else None,
        harness=str(getattr(args, "harness", "") or ""),
        out=getattr(args, "out", None),
        k_attempts=3 if k_raw is None else int(k_raw),
        effort_frontier=str(getattr(args, "effort_frontier", "off") or "off"),
        reasoning_effort=getattr(args, "reasoning_effort", None),
        llm_url=getattr(args, "llm_url", None),
        strict_gate=bool(getattr(args, "strict_gate", False)),
        bridge=bridge,
    )
    if getattr(args, "json", False):
        print(
            json.dumps(
                {
                    "harness_verdict": report.to_dict(),
                    "ship_gate": gate.as_dict(),
                    "verdict_path": str(verdict_path),
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print(
            (
                f"  harness evaluation: {getattr(args, 'harness', '')} on {dataset_label} ("
                f"{report.n_test} task(s), k={report.k_attempts})"
            )
        )
        for line in plain_harness_verdict(report):
            print(f"  {line}")
        print(f"  ship-gate: {gate.status.upper()} — {gate.reason}")
        print(f"  saved: {verdict_path}")
    return EXIT_BLOCKED if gate.blocks_export else EXIT_OK


@contextlib.contextmanager
def _stops_cleanly() -> Any:
    import signal
    import threading

    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
    ):
        yield
        return
    from actuator.cli.launch import stops_on_sigterm

    with stops_on_sigterm():
        yield


def _validate_harness_config(
    cfg: _HarnessEvalConfig,
) -> tuple[str, str, Path, str, str | None, str]:
    from actuator.harness.contracts import (
        DOCKER_UNAVAILABLE_CODE,
        container_runs_refusal,
        container_runtime_refusal,
        reasoning_control,
    )
    from actuator.recipes.stages import AGENT_TASKS_PLATFORM_CODE

    harness_name = str(cfg.harness or "").strip()
    if not harness_name:
        raise ActuatorRefusal(
            "Name the agent harness to judge in (for example pi). Nothing was judged."
        )
    if cfg.bridge is None:
        platform_reason = container_runs_refusal()
        if platform_reason is not None:
            raise ActuatorRefusal(
                f"{platform_reason} Nothing was judged.", code=AGENT_TASKS_PLATFORM_CODE
            )
        runtime_reason = container_runtime_refusal()
        if runtime_reason is not None:
            raise ActuatorRefusal(
                f"{runtime_reason} Nothing was judged.", code=DOCKER_UNAVAILABLE_CODE
            )
        from actuator.recipes.pipeline import harness_runnable_refusal

        not_runnable = harness_runnable_refusal(harness_name)
        if not_runnable is not None:
            raise ActuatorRefusal(
                f"{not_runnable} Nothing was judged.",
                code="refused",
                facts={"harness": harness_name},
            )
    if not cfg.dataset or not str(cfg.dataset).strip():
        raise ActuatorRefusal(
            (
                "With --harness, pass --eval harbor:<owner/repo> (or a local Harbor task "
                "directory), --against BASE, and --out DIR. Nothing was judged."
            )
        )
    if not cfg.against or not str(cfg.against).strip():
        raise ActuatorRefusal(
            (
                "With --harness, paired evaluation requires --against BASE (the baseline "
                "model to compare against). Nothing was judged."
            )
        )
    if cfg.out is None or not str(cfg.out).strip():
        raise ActuatorRefusal(
            "With --harness, pass --out DIR to write harness_verdict.json. Nothing was judged."
        )
    out_dir = Path(str(cfg.out)).expanduser()
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ActuatorRefusal(
            f"{out_dir} already holds files; harness evaluation writes into a new or empty "
            "directory and never replaces an existing one. Pass a new --out DIR. Nothing was judged."
        )
    if cfg.k_attempts < 1:
        raise ActuatorRefusal(
            f"--k-attempts must be >= 1, got {cfg.k_attempts}. Nothing was judged."
        )
    effort_mode = str(cfg.effort_frontier or "off").strip().lower()
    if effort_mode not in ("off", "full"):
        raise ActuatorRefusal(
            f"--effort-frontier must be 'off' or 'full', got {effort_mode!r}. Nothing was judged."
        )
    try:
        asked_effort = reasoning_control(cfg.reasoning_effort)
    except ValueError as exc:
        raise ActuatorRefusal(f"--reasoning-effort: {exc}. Nothing was judged.") from None
    explicit_url = (
        cfg.llm_url or os.environ.get("ACTUATOR_LLM_URL") or os.environ.get("OPENAI_BASE_URL") or ""
    ).strip()
    return harness_name, str(cfg.against).strip(), out_dir, effort_mode, asked_effort, explicit_url


def _resolve_harness_server(
    stack: contextlib.ExitStack,
    *,
    bridge: Any | None,
    explicit_url: str,
    base_model: str,
    candidate_model: str,
) -> tuple[str, str | None]:
    from actuator.recipes.pipeline import (
        _is_local_lora_adapter_dir,
        _listed_model_ids,
        _normalize_vllm_base_url,
        _served_models,
        _serves_model,
    )

    if bridge is not None:
        return explicit_url or "http://127.0.0.1:8000/v1", None
    if explicit_url:
        return explicit_url, None
    default_url = "http://127.0.0.1:8000"
    default_entries = _served_models(default_url)
    loads_adapter = _is_local_lora_adapter_dir(candidate_model) is not None
    default_unusable = ""
    if default_entries is not None and not _serves_model(default_entries, base_model):
        default_unusable = (
            f"A model server answers at {default_url}, but it serves "
            f"{_listed_model_ids(default_entries)}, not {base_model}. "
        )
    elif default_entries is not None and loads_adapter:
        default_unusable = (
            f"The model server at {default_url} serves {base_model}, but the adapter being judged must be loaded into "
            "the server, which needs a vLLM server Actuator starts itself (with adapters enabled), or one named with --llm-url. "
        )
    if default_entries is not None and not default_unusable:
        print(
            f"  Using the model server already running at {default_url}: it serves {base_model}.",
            file=sys.stderr,
            flush=True,
        )
        return f"{default_url}/v1", None

    from actuator.cli import launch
    from actuator.recipes.hardware import detect

    managed_ctx = getattr(launch, "managed_vllm_server", None)
    if callable(managed_ctx) and detect().kind == "cuda":
        try:
            managed_base = _normalize_vllm_base_url(
                stack.enter_context(
                    managed_ctx(
                        base_model,
                        enable_lora=True,
                        max_loras=4,
                        max_lora_rank=64,
                        enable_sleep_mode=False,
                        port=0,
                    )
                )
            )
            return f"{managed_base}/v1", managed_base
        except Exception as exc:
            raise ActuatorRefusal(
                f"{default_unusable}Starting a vLLM server to judge on failed: {exc}. Free the graphics card, "
                "or start an OpenAI-compatible server that serves the model and pass --llm-url / set ACTUATOR_LLM_URL. Nothing was judged."
            ) from exc
    raise ActuatorRefusal(
        (default_unusable or f"No OpenAI-compatible model server answers at {default_url}/v1. ")
        + f"Actuator starts its own vLLM server only on an NVIDIA graphics card. Start a server here that serves {base_model} under that name "
        "and pass --llm-url or set ACTUATOR_LLM_URL. Nothing was judged."
    )


def _run_harness_arms(
    runner: Any,
    task_dirs: list[Path],
    cfg: _HarnessEvalConfig,
    *,
    dataset_label: str,
    base_model: str,
    served_candidate: str,
    llm_url: str,
    eval_effort: str | None,
    harness_patch_dir: Path | None,
) -> tuple[list[Any], list[Any], dict[str, list[Any]] | None]:
    from actuator.harness.contracts import HarnessTarget

    harness_name = str(cfg.harness or "").strip()
    effort_mode = str(cfg.effort_frontier or "off").strip().lower()

    def _run_pair(effort: str | None, b_pfx: str, c_pfx: str) -> tuple[list[Any], list[Any]]:
        b_tgt = HarnessTarget(
            name=harness_name, dataset=dataset_label, model=base_model, reasoning_effort=effort
        )
        c_tgt = HarnessTarget(
            name=harness_name,
            dataset=dataset_label,
            model=served_candidate,
            reasoning_effort=effort,
        )
        b_out = list(
            runner.run_rollouts(
                _build_harness_requests(
                    task_dirs,
                    target=b_tgt,
                    model_name=base_model,
                    llm_url=llm_url,
                    k_attempts=cfg.k_attempts,
                    arm_prefix=b_pfx,
                )
            )
        )
        c_out = list(
            runner.run_rollouts(
                _build_harness_requests(
                    task_dirs,
                    target=c_tgt,
                    model_name=served_candidate,
                    llm_url=llm_url,
                    k_attempts=cfg.k_attempts,
                    arm_prefix=c_pfx,
                    harness_patch_dir=harness_patch_dir,
                )
            )
        )
        return b_out, c_out

    base_rollouts, cand_rollouts = _run_pair(eval_effort, "base", "candidate")
    effort_arms: dict[str, list[Any]] | None = None
    if effort_mode == "full":
        effort_arms = {}
        for effort in ("low", "high"):
            effort_arms[f"base_{effort}"], effort_arms[f"candidate_{effort}"] = _run_pair(
                effort, f"base-{effort}", f"cand-{effort}"
            )
    return base_rollouts, cand_rollouts, effort_arms


def _extract_harness_options(options: Mapping[str, Any]) -> dict[str, Any]:
    unknown = [k for k in options if k not in _HARNESS_OPTION_DEFAULTS]
    if unknown:
        raise TypeError(f"judge_in_harness() got an unexpected keyword argument {unknown[0]!r}")
    return {**_HARNESS_OPTION_DEFAULTS, **options}


def judge_in_harness(
    artifact: str,
    *,
    against: str | None,
    dataset: str | None,
    harness: str,
    out: str | Path | None,
    **options: Any,
) -> tuple[Any, Any, Path, str]:
    """Judge ``artifact`` against ``against`` inside ``harness`` on ``dataset`` Harbor tasks."""
    opts = _extract_harness_options(options)
    opts["strict_gate"] = bool(opts["strict_gate"])
    cfg = _HarnessEvalConfig(
        artifact=artifact, against=against, dataset=dataset, harness=harness, out=out, **opts
    )
    with _stops_cleanly():
        return _judge_in_harness(cfg)


def _judge_in_harness(cfg: _HarnessEvalConfig) -> tuple[Any, Any, Path, str]:
    from actuator.audit.shipgate import evaluate_harness_ship_gate
    from actuator.eval.harness_verdict import evaluate_harness_verdict, read_trained_reasoning
    from actuator.harness.contracts import reasoning_effort_for, reasoning_setting
    from actuator.recipes.pipeline import (
        _is_llm_endpoint_reachable,
        _is_local_lora_adapter_dir,
        _listed_model_ids,
        _refuse_wrong_served_model,
        _registered_model_name,
        _served_models,
        _serves_model,
    )

    _, base_model, out_dir, _, asked_effort, explicit_url = _validate_harness_config(cfg)
    candidate_model, harness_patch_dir = _resolve_harness_candidate(
        str(cfg.artifact), base_model=base_model
    )
    by_name = _is_local_lora_adapter_dir(candidate_model) is None and candidate_model != base_model
    if cfg.bridge is None and explicit_url:
        if not _is_llm_endpoint_reachable(explicit_url):
            raise ActuatorRefusal(
                f"Configured LLM endpoint {explicit_url!r} is not reachable. Start your OpenAI-compatible "
                "inference server (vLLM, Ollama, llama-server, or MLX server) before running `actuator eval --harness`. Nothing was judged."
            )
        _refuse_wrong_served_model(
            explicit_url, [base_model, *([candidate_model] if by_name else [])]
        )
    elif cfg.bridge is None and by_name:
        default_url = "http://127.0.0.1:8000"
        entries = _served_models(default_url)
        if entries is None or not all(
            _serves_model(entries, n) for n in (base_model, candidate_model)
        ):
            listed = (
                f"The model server at {default_url} serves {_listed_model_ids(entries)}. "
                if entries is not None
                else ""
            )
            raise ActuatorRefusal(
                f"{listed}{candidate_model} is a whole model, not an adapter, so the vLLM server Actuator starts "
                f"(serving {base_model}) cannot serve it too. Start a server that serves both models under those names "
                "and pass --llm-url or set ACTUATOR_LLM_URL. Nothing was judged."
            )
    if cfg.harness_patch is not None:
        given_patch = Path(str(cfg.harness_patch)).expanduser()
        if not given_patch.is_dir():
            raise ActuatorRefusal(
                (
                    f"harness_patch {given_patch} is not a folder; give the harness patch "
                    "folder a run or bundle kept. Nothing was judged."
                )
            )
        if harness_patch_dir is not None and harness_patch_dir.resolve() != given_patch.resolve():
            raise ActuatorRefusal(
                (
                    f"{cfg.artifact} already carries the harness patch {harness_patch_dir}, "
                    f"and another ({given_patch}) was given: judge one of them. Nothing was "
                    "judged."
                )
            )
        harness_patch_dir = given_patch

    dataset_label, _root, task_dirs = _resolve_harbor_dataset(str(cfg.dataset))
    trained_reasoning = read_trained_reasoning(str(cfg.artifact))
    eval_effort = asked_effort or reasoning_effort_for(trained_reasoning)

    with contextlib.ExitStack() as stack:
        llm_url, managed_base = _resolve_harness_server(
            stack,
            bridge=cfg.bridge,
            explicit_url=explicit_url,
            base_model=base_model,
            candidate_model=candidate_model,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        if cfg.bridge is None:
            from actuator.adapters.trl.harbor_openenv import HarborOpenEnvBridge

            served = _served_models(llm_url) or []
            at_once = 1
            if any(str(e.get("owned_by") or "") == "vllm" for e in served):
                from actuator.harness.hygiene import default_max_concurrent_containers

                at_once = default_max_concurrent_containers(list(task_dirs))
            runner: Any = HarborOpenEnvBridge(
                trials_dir=out_dir / "trials",
                trace_dir=out_dir / "traces",
                max_concurrent_containers=at_once,
            )
        else:
            runner = cfg.bridge

        try:
            with _registered_model_name(
                llm_url,
                candidate_model,
                register_live=(cfg.bridge is None or managed_base is not None),
                prefix="eval-cand",
            ) as served_candidate:
                base_rollouts, candidate_rollouts, effort_arms = _run_harness_arms(
                    runner,
                    task_dirs,
                    cfg,
                    dataset_label=dataset_label,
                    base_model=base_model,
                    served_candidate=served_candidate,
                    llm_url=llm_url,
                    eval_effort=eval_effort,
                    harness_patch_dir=harness_patch_dir,
                )
        except ModuleNotFoundError as exc:
            raise ActuatorRefusal(
                f"Harness evaluation requires the OpenEnv + Harbor runtime ({exc.name} is missing). "
                f"Install the [harness] extra ({install_command('harness')}), then retry."
            ) from exc

    report = evaluate_harness_verdict(
        base_rollouts,
        candidate_rollouts,
        k_attempts=cfg.k_attempts,
        expected_n=len(task_dirs),
        effort_frontier_arms=effort_arms,
        trained_reasoning=trained_reasoning,
        evaluated_reasoning=reasoning_setting(eval_effort),
    )
    verdict_path = out_dir / "harness_verdict.json"
    verdict_path.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return (
        report,
        evaluate_harness_ship_gate(report, strict=bool(cfg.strict_gate)),
        verdict_path,
        dataset_label,
    )
