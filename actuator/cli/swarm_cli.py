"""``actuator swarm {rollout|filter|eval|train}`` CLI command.

Pure stdlib at import time (zero PyTorch imports). Drives leaderless shared-board
local multi-agent rollouts, collaborative own-turn trace filtering, paired
Team@k / Solo / silence / anchoring evaluation, and one-liner local swarm
self-distillation without requiring Docker or a central orchestrator.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = ["COMMAND", "HELP", "add_arguments", "run"]

COMMAND = "swarm"
HELP = "run local multi-agent swarm rollouts, filter collaborative traces, evaluate Team@k/silence, or train a swarm"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".partial")
    try:
        staged.write_text(text, encoding="utf-8")
        staged.replace(path)
    except Exception:
        staged.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )


def _validate_positive(name: str, value: int | None, *, minimum: int = 1) -> None:
    if value is not None and value < minimum:
        raise ActuatorRefusal(f"{name} must be >= {minimum}, got {value}")


def _task_to_jsonl_row(task: Mapping[str, Any]) -> dict[str, Any]:
    raw_row = task.get("row")
    row = dict(raw_row) if isinstance(raw_row, Mapping) else {}
    row["task_id"] = str(task.get("task_id") or row.get("task_id") or "")
    row["prompt"] = str(task.get("prompt") or row.get("prompt") or "")
    if task.get("answer") is not None and "answer" not in row:
        row["answer"] = task["answer"]
    if task.get("tests") is not None and "tests" not in row:
        row["tests"] = task["tests"]
    if task.get("reference") is not None and "reference" not in row:
        row["reference"] = task["reference"]
    if task.get("env_name") and "env_name" not in row:
        row["env_name"] = str(task["env_name"])
    return row


def _split_tasks_disjoint(
    tasks: Sequence[Mapping[str, Any]],
    *,
    train_tasks: int | None,
    eval_tasks: int | None,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split tasks into strictly disjoint train and eval lists by ``task_id``."""
    from actuator.harness.swarm_board import split_swarm_tasks_disjoint

    return split_swarm_tasks_disjoint(
        tasks,
        train_tasks=train_tasks,
        eval_tasks=eval_tasks,
        seed=seed,
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register ``actuator swarm`` subcommands (rollout, filter, eval, train)."""
    sub = parser.add_subparsers(dest="swarm_action", metavar="{rollout,filter,eval,train}")

    # 1. actuator swarm rollout
    rollout = sub.add_parser(
        "rollout",
        help="collect leaderless shared-board multi-agent rollouts on a task set",
    )
    rollout.add_argument(
        "--model",
        required=True,
        metavar="MODEL",
        help="model identifier (Hugging Face repo ID or local path)",
    )
    rollout.add_argument(
        "--tasks",
        required=True,
        metavar="SPEC",
        help="task source: built-in env:<name> (e.g. env:math-verify, env:python-exec) or local .jsonl",
    )
    rollout.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="output directory for rollouts.jsonl and rollout_summary.json",
    )
    rollout.add_argument(
        "--agents",
        type=int,
        default=4,
        metavar="K",
        help="number of peer agents on the shared board (default: 4)",
    )
    rollout.add_argument(
        "--rounds",
        type=int,
        default=3,
        metavar="R",
        help="maximum coordination rounds per task (default: 3)",
    )
    rollout.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        metavar="N",
        help="cap the number of tasks evaluated from --tasks",
    )
    rollout.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        metavar="N",
        help="maximum generated tokens per agent turn (default: 1024)",
    )
    rollout.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        metavar="FLOAT",
        help="sampling temperature (default: 0.7)",
    )
    rollout.add_argument(
        "--llm-url",
        default=None,
        metavar="URL",
        help="optional OpenAI-compatible local server URL (vLLM, llama-server, mlx_lm.server)",
    )
    rollout.add_argument(
        "--adapter",
        default=None,
        metavar="PATH",
        help="optional LoRA adapter directory to load onto --model",
    )
    rollout.add_argument(
        "--solo",
        action="store_true",
        default=False,
        help="run token-matched single-agent solo baseline instead of a multi-agent team",
    )
    rollout.add_argument(
        "--seed",
        type=int,
        default=42,
        metavar="INT",
        help="deterministic random seed (default: 42)",
    )
    rollout.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="emit structured JSON output",
    )

    # 2. actuator swarm filter
    flt = sub.add_parser(
        "filter",
        help="filter collaborative passing swarm transcripts into own-turn masked JSONL",
    )
    flt.add_argument(
        "input_jsonl",
        metavar="INPUT_JSONL",
        help="path to rollouts.jsonl emitted by `actuator swarm rollout`",
    )
    flt.add_argument(
        "--out",
        required=True,
        metavar="FILE",
        help="output JSONL file path for per-agent own-turn training rows",
    )
    flt.add_argument(
        "--min-reward",
        type=float,
        default=1.0,
        metavar="FLOAT",
        help="minimum verified agent reward to keep a perspective (default: 1.0)",
    )
    flt.add_argument(
        "--min-active-agents",
        type=int,
        default=2,
        metavar="N",
        help="minimum number of non-silent agents posting to the board per task (default: 2)",
    )
    flt.add_argument(
        "--min-board-messages",
        type=int,
        default=2,
        metavar="N",
        help="minimum total shared-board messages per task (default: 2)",
    )
    flt.add_argument(
        "--no-redact-pii",
        action="store_true",
        default=False,
        help="disable default secret/PII redaction on imported traces",
    )
    flt.add_argument(
        "--keep-reasoning-blobs",
        action="store_true",
        default=False,
        help="preserve opaque encrypted reasoning blocks instead of stripping them",
    )
    flt.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="emit structured JSON output",
    )

    # 3. actuator swarm eval
    ev = sub.add_parser(
        "eval",
        help="measure Team@k vs. Solo accuracy, silent-agent rate, and anchoring (with optional paired Verdict)",
    )
    ev.add_argument(
        "model",
        metavar="MODEL",
        help="model identifier or local checkpoint path to evaluate",
    )
    ev.add_argument(
        "--tasks",
        required=True,
        metavar="SPEC",
        help="held-out task source: env:<name> or local .jsonl",
    )
    ev.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="output directory for swarm_verdict.json and receipt.json",
    )
    ev.add_argument(
        "--against",
        default=None,
        metavar="BASE",
        help="optional base model for paired Base vs. Trained swarm Verdict",
    )
    ev.add_argument(
        "--adapter",
        default=None,
        metavar="PATH",
        help="optional LoRA adapter directory for the evaluated model",
    )
    ev.add_argument(
        "--base-adapter",
        default=None,
        metavar="PATH",
        help="optional LoRA adapter directory for the --against baseline model",
    )
    ev.add_argument(
        "--agents",
        type=int,
        default=4,
        metavar="K",
        help="number of peer agents per team (default: 4)",
    )
    ev.add_argument(
        "--rounds",
        type=int,
        default=3,
        metavar="R",
        help="maximum coordination rounds per task (default: 3)",
    )
    ev.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        metavar="N",
        help="cap the number of held-out tasks evaluated",
    )
    ev.add_argument(
        "--no-solo",
        action="store_true",
        default=False,
        help="skip token-matched Solo baseline rollouts",
    )
    ev.add_argument(
        "--llm-url",
        default=None,
        metavar="URL",
        help="optional OpenAI-compatible server URL for the evaluated model",
    )
    ev.add_argument(
        "--base-llm-url",
        default=None,
        metavar="URL",
        help="optional OpenAI-compatible server URL for the --against baseline model",
    )
    ev.add_argument(
        "--seed",
        type=int,
        default=42,
        metavar="INT",
        help="deterministic random seed (default: 42)",
    )
    ev.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="emit structured JSON output",
    )

    # 4. actuator swarm train
    tr = sub.add_parser(
        "train",
        help="end-to-end local swarm self-distillation: disjoint split -> rollout -> filter -> train -> paired Verdict",
    )
    tr.add_argument(
        "--model",
        required=True,
        metavar="MODEL",
        help="base model to collect rollouts from and fine-tune (e.g. Qwen/Qwen3-4B)",
    )
    tr.add_argument(
        "--tasks",
        required=True,
        metavar="SPEC",
        help="task source split strictly by task_id into disjoint train and eval sets",
    )
    tr.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="output directory for splits, rollouts, filtered dataset, adapter, and swarm_train_report.json",
    )
    tr.add_argument(
        "--method",
        choices=("sft", "sdft"),
        default="sft",
        help="training method on filtered collaborative perspectives (default: sft)",
    )
    tr.add_argument(
        "--agents",
        type=int,
        default=4,
        metavar="K",
        help="number of peer agents per team (default: 4)",
    )
    tr.add_argument(
        "--rounds",
        type=int,
        default=3,
        metavar="R",
        help="maximum coordination rounds per task (default: 3)",
    )
    tr.add_argument(
        "--steps",
        type=int,
        default=60,
        metavar="N",
        help="training optimization steps (default: 60)",
    )
    tr.add_argument(
        "--train-tasks",
        type=int,
        default=None,
        metavar="N",
        help="number of unique task_ids allocated to training rollouts (default: ~70%%)",
    )
    tr.add_argument(
        "--eval-tasks",
        type=int,
        default=None,
        metavar="N",
        help="number of strictly unseen unique task_ids allocated to paired swarm Verdict (default: ~30%%)",
    )
    tr.add_argument(
        "--min-active-agents",
        type=int,
        default=2,
        metavar="N",
        help="minimum non-silent agents required per kept training transcript (default: 2)",
    )
    tr.add_argument(
        "--min-board-messages",
        type=int,
        default=2,
        metavar="N",
        help="minimum board messages required per kept training transcript (default: 2)",
    )
    tr.add_argument(
        "--low-memory",
        action="store_true",
        default=False,
        help="use the low-memory training preset for 8-16 GB consumer GPUs",
    )
    tr.add_argument(
        "--llm-url",
        default=None,
        metavar="URL",
        help="optional OpenAI-compatible local server URL for rollout/eval generation",
    )
    tr.add_argument(
        "--seed",
        type=int,
        default=42,
        metavar="INT",
        help="deterministic random seed for task splitting, rollouts, and eval (default: 42)",
    )
    tr.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="validate inputs and print the deterministic execution plan without loading models or writing files",
    )
    tr.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="emit structured JSON output",
    )


def _cmd_rollout(args: argparse.Namespace) -> int:
    from actuator.harness.swarm_board import SwarmRolloutConfig, run_swarm_rollouts

    _validate_positive("--agents", args.agents)
    _validate_positive("--rounds", args.rounds)
    _validate_positive("--max-tasks", args.max_tasks)
    _validate_positive("--max-new-tokens", args.max_new_tokens)

    env_name = args.tasks if str(args.tasks).strip().startswith("env:") else "env:math-verify"
    cfg = SwarmRolloutConfig(
        k_agents=int(args.agents),
        max_rounds=int(args.rounds),
        max_new_tokens=int(args.max_new_tokens),
        temperature=float(args.temperature),
        seed=int(args.seed),
        solo=bool(args.solo),
        env_name=env_name,
    )
    summary = run_swarm_rollouts(
        args.tasks,
        args.out,
        model=args.model,
        adapter_path=args.adapter,
        llm_url=args.llm_url,
        config=cfg,
        max_tasks=args.max_tasks,
    )
    if args.as_json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        metrics = summary.get("metrics") if isinstance(summary.get("metrics"), Mapping) else summary
        mode = "solo" if args.solo else f"Team@{args.agents}"
        print(f"Swarm rollout ({mode}) complete -> {summary.get('rollouts_path')}")
        print(
            f"  tasks={metrics.get('n_tasks', 0)}  "
            f"team_accuracy={float(metrics.get('team_accuracy', 0.0)):.1%}  "
            f"silent_agent_rate={float(metrics.get('silent_agent_rate', 0.0)):.1%}  "
            f"anchoring_rate={float(metrics.get('anchoring_rate', 0.0)):.1%}"
        )
    return 0


def _cmd_filter(args: argparse.Namespace) -> int:
    from actuator.data.traces import import_swarm_traces

    _validate_positive("--min-active-agents", args.min_active_agents, minimum=1)
    _validate_positive("--min-board-messages", args.min_board_messages, minimum=0)

    res = import_swarm_traces(
        args.input_jsonl,
        args.out,
        min_reward=float(args.min_reward),
        min_active_agents=int(args.min_active_agents),
        min_board_messages=int(args.min_board_messages),
        require_pass=True,
        redact_secrets=not bool(args.no_redact_pii),
        strip_reasoning_blobs=not bool(args.keep_reasoning_blobs),
    )
    if args.as_json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        print(f"Swarm trace filter complete -> {res.get('out')}")
        print(
            f"  kept={res.get('kept', 0)} perspectives  "
            f"transcripts={res.get('total_transcripts', 0)}  "
            f"dropped_failed={res.get('dropped_failed', 0)}  "
            f"dropped_silent={res.get('dropped_silent', 0)}"
        )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from actuator.eval.cli import _resolve_artifact
    from actuator.eval.swarm_eval import run_swarm_eval

    _validate_positive("--agents", args.agents)
    _validate_positive("--rounds", args.rounds)
    _validate_positive("--max-tasks", args.max_tasks)

    model_ref = _resolve_artifact(str(args.model))
    against_ref = _resolve_artifact(str(args.against)) if args.against else None

    res = run_swarm_eval(
        model_ref,
        args.tasks,
        args.out,
        against=against_ref,
        adapter_path=args.adapter,
        base_adapter_path=args.base_adapter,
        llm_url=args.llm_url,
        base_llm_url=args.base_llm_url,
        k_agents=int(args.agents),
        max_rounds=int(args.rounds),
        max_tasks=args.max_tasks,
        include_solo=not bool(args.no_solo),
        seed=int(args.seed),
    )
    if args.as_json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        trained = res.get("trained") if isinstance(res.get("trained"), Mapping) else {}
        print(f"Swarm eval verdict: {res.get('verdict')} (silence_regressed={res.get('silence_regressed')})")
        print(
            f"  Team@{args.agents} acc={float(trained.get('team_accuracy', 0.0)):.1%}  "
            f"silent={float(trained.get('silent_agent_rate', 0.0)):.1%}  "
            f"anchoring={float(trained.get('anchoring_rate', 0.0)):.1%}"
        )
        if trained.get("solo_accuracy") is not None:
            print(f"  Solo acc={float(trained['solo_accuracy']):.1%}")
        print(f"  verdict={res.get('verdict_path')}  receipt={res.get('receipt_path')}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from actuator.harness.swarm_board import SwarmRolloutConfig, load_swarm_tasks

    _validate_positive("--agents", args.agents)
    _validate_positive("--rounds", args.rounds)
    _validate_positive("--steps", args.steps)
    _validate_positive("--min-active-agents", args.min_active_agents, minimum=1)
    _validate_positive("--min-board-messages", args.min_board_messages, minimum=0)

    if not str(args.model or "").strip():
        raise ActuatorRefusal("--model must be a non-empty Hugging Face model ID or local path.")

    env_name = args.tasks if str(args.tasks).strip().startswith("env:") else "env:math-verify"
    tasks, env = load_swarm_tasks(args.tasks, seed=int(args.seed), env_name=env_name)
    train_tasks_list, eval_tasks_list = _split_tasks_disjoint(
        tasks,
        train_tasks=args.train_tasks,
        eval_tasks=args.eval_tasks,
        seed=int(args.seed),
    )
    train_ids = sorted({str(t["task_id"]) for t in train_tasks_list})
    eval_ids = sorted({str(t["task_id"]) for t in eval_tasks_list})
    canonical_env = f"env:{env.name}" if getattr(env, "name", None) else env_name
    out_dir = Path(args.out).expanduser()

    plan: dict[str, Any] = {
        "schema": "actuator.swarm-train-plan/v1",
        "dry_run": bool(args.dry_run),
        "model": str(args.model),
        "tasks_source": str(args.tasks),
        "env_name": canonical_env,
        "out_dir": str(out_dir),
        "seed": int(args.seed),
        "split": {
            "total_tasks": len(tasks),
            "train_tasks": len(train_tasks_list),
            "eval_tasks": len(eval_tasks_list),
            "disjoint_task_ids": len(set(train_ids) & set(eval_ids)) == 0,
            "train_task_ids_sample": train_ids[:5],
            "eval_task_ids_sample": eval_ids[:5],
        },
        "rollout": {
            "agents": int(args.agents),
            "rounds": int(args.rounds),
            "planned_agent_trajectories": len(train_tasks_list) * int(args.agents),
            "llm_url": args.llm_url,
        },
        "filter": {
            "min_reward": 1.0,
            "min_active_agents": int(args.min_active_agents),
            "min_board_messages": int(args.min_board_messages),
            "redact_secrets": True,
            "strip_reasoning_blobs": True,
            "own_turn_loss_masking": True,
        },
        "training": {
            "method": str(args.method),
            "goal": "self-distill" if args.method == "sdft" else "sft",
            "preset": "low-memory" if args.low_memory else "balanced",
            "steps": int(args.steps),
            "assistant_only_loss": args.method == "sft",
        },
        "eval": {
            "paired_against": str(args.model),
            "agents": int(args.agents),
            "rounds": int(args.rounds),
            "eval_tasks": len(eval_tasks_list),
            "include_solo": True,
            "checks": ["team_accuracy", "solo_accuracy", "silent_agent_rate", "anchoring_rate"],
        },
    }

    if args.dry_run:
        if args.as_json:
            print(json.dumps(plan, indent=2, sort_keys=True))
        else:
            print("Actuator Swarm Train — dry-run plan (read-only, nothing was written)")
            print(f"  model:   {args.model}")
            print(f"  tasks:   {args.tasks} ({canonical_env})")
            print(
                f"  split:   {len(train_tasks_list)} train / {len(eval_tasks_list)} unseen eval "
                f"(strictly disjoint by task_id, seed={args.seed})"
            )
            print(
                f"  rollout: Team@{args.agents} x {args.rounds} rounds -> "
                f"{len(train_tasks_list) * int(args.agents)} agent trajectories"
            )
            print(
                f"  filter:  min_reward=1.0, min_active_agents={args.min_active_agents}, "
                f"min_board_messages={args.min_board_messages}, own-turn loss masking"
            )
            print(
                f"  train:   method={args.method}, preset={'low-memory' if args.low_memory else 'balanced'}, "
                f"steps={args.steps}"
            )
            print(
                f"  eval:    paired Base vs. Trained Team@{args.agents} + Solo + silence/anchoring "
                f"Verdict on {len(eval_tasks_list)} unseen tasks"
            )
        return 0

    import actuator
    from actuator.data.traces import import_swarm_traces
    from actuator.eval.swarm_eval import run_swarm_eval
    from actuator.harness.swarm_board import run_swarm_rollouts

    out_dir.mkdir(parents=True, exist_ok=True)
    train_tasks_path = out_dir / "train_tasks.jsonl"
    eval_tasks_path = out_dir / "eval_tasks.jsonl"
    _atomic_write_text(
        train_tasks_path,
        "".join(json.dumps(_task_to_jsonl_row(t), ensure_ascii=False) + "\n" for t in train_tasks_list),
    )
    _atomic_write_text(
        eval_tasks_path,
        "".join(json.dumps(_task_to_jsonl_row(t), ensure_ascii=False) + "\n" for t in eval_tasks_list),
    )

    rollout_dir = out_dir / "rollouts"
    rollout_cfg = SwarmRolloutConfig(
        k_agents=int(args.agents),
        max_rounds=int(args.rounds),
        seed=int(args.seed),
        env_name=canonical_env,
    )
    rollout_summary = run_swarm_rollouts(
        train_tasks_path,
        rollout_dir,
        model=args.model,
        llm_url=args.llm_url,
        config=rollout_cfg,
    )

    filtered_path = out_dir / "swarm_dataset.jsonl"
    filter_summary = import_swarm_traces(
        rollout_summary["rollouts_path"],
        filtered_path,
        min_reward=1.0,
        min_active_agents=int(args.min_active_agents),
        min_board_messages=int(args.min_board_messages),
        require_pass=True,
        redact_secrets=True,
        strip_reasoning_blobs=True,
    )

    train_dir = out_dir / "train"
    train_overrides: dict[str, Any] = {"steps": int(args.steps)}
    if args.method == "sft":
        train_overrides["assistant_only_loss"] = True
    train_res = actuator.train(
        data=filtered_path,
        model=args.model,
        goal="self-distill" if args.method == "sdft" else "sft",
        preset="low-memory" if args.low_memory else "balanced",
        eval_mode="none",
        out=train_dir,
        overwrite=True,
        **train_overrides,
    )
    if train_res.exit_code != 0 or train_res.artifact is None:
        raise ActuatorRefusal(
            f"Swarm training step failed (exit_code={train_res.exit_code}) under {train_dir}."
        )

    trained_artifact = Path(train_res.artifact)
    is_adapter = trained_artifact.is_dir() and (trained_artifact / "adapter_config.json").is_file()
    eval_model_path = str(args.model) if is_adapter else str(trained_artifact)
    eval_adapter_path = str(trained_artifact) if is_adapter else None

    eval_dir = out_dir / "eval"
    # Never route the newly trained local checkpoint/adapter through args.llm_url
    # (which serves the untouched base model); only pass base_llm_url for the base arm.
    eval_summary = run_swarm_eval(
        eval_model_path,
        eval_tasks_path,
        eval_dir,
        against=args.model,
        adapter_path=eval_adapter_path,
        llm_url=None,
        base_llm_url=args.llm_url,
        k_agents=int(args.agents),
        max_rounds=int(args.rounds),
        include_solo=True,
        seed=int(args.seed),
    )

    report: dict[str, Any] = {
        "schema": "actuator.swarm-train/v1",
        "model": str(args.model),
        "tasks_source": str(args.tasks),
        "env_name": canonical_env,
        "seed": int(args.seed),
        "out_dir": str(out_dir),
        "split": {
            "train_tasks_path": str(train_tasks_path),
            "eval_tasks_path": str(eval_tasks_path),
            "train_count": len(train_tasks_list),
            "eval_count": len(eval_tasks_list),
            "disjoint_task_ids": True,
        },
        "rollout": rollout_summary,
        "filter": filter_summary,
        "train": {
            "method": str(args.method),
            "steps": int(args.steps),
            "out_dir": str(train_dir),
            "artifact_path": str(trained_artifact),
            "artifact_is_adapter": is_adapter,
            "receipt_path": str(train_res.receipt_path) if train_res.receipt_path else None,
            "exit_code": int(train_res.exit_code),
        },
        "eval": eval_summary,
        "verdict": eval_summary.get("verdict"),
        "silence_regressed": bool(eval_summary.get("silence_regressed", False)),
    }
    report_path = out_dir / "swarm_train_report.json"
    _atomic_write_json(report_path, report)
    report["report_path"] = str(report_path)

    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"Swarm training complete -> {report_path}")
        print(
            f"  verdict={report['verdict']}  "
            f"silence_regressed={report['silence_regressed']}  "
            f"artifact={trained_artifact}"
        )
    return 0


def run(args: argparse.Namespace) -> int:
    """Dispatch ``actuator swarm <action>``."""
    action = getattr(args, "swarm_action", None)
    if action == "rollout":
        return _cmd_rollout(args)
    if action == "filter":
        return _cmd_filter(args)
    if action == "eval":
        return _cmd_eval(args)
    if action == "train":
        return _cmd_train(args)
    raise ActuatorRefusal(
        "Specify a swarm subcommand: rollout, filter, eval, or train "
        "(run `actuator swarm --help`)."
    )
