"""Native Apple Silicon MLX harness RL training block helpers."""

from __future__ import annotations

import importlib.util
import json
import math
import platform
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.audit.evidence import write_with_digest
from actuator.errors import ActuatorRefusal
from actuator.recipes.pipeline.receipts import _step_config_digest
from actuator.recipes.pipeline.runtime import _STOP_SENTINEL, StepRunState
from actuator.recipes.pipeline.types import (
    EXPORT_ADAPTER_DIR,
    _combine_model_and_revision,
    _extract_pinned_base_ref,
    _write_json_atomic,
)
from actuator.recipes.schema import hub_source
from actuator.recipes.stages import (
    StepSpec,
    acl_allows_target,
    intersect_acl_scopes,
    is_public_acl_scope,
    validate_acl_scope,
)


def _check_acl_and_elig_batch(
    scopes: list[str], ineligible: int, default_acl: str, target_acl: str, path: Path, label: str
) -> str:
    if ineligible:
        raise ActuatorRefusal(
            (
                f"Refusing MLX harness_adapter on {ineligible} non-public {label}(s) in {path}"
                " missing weight_eligible=True."
            ),
            code="refused",
            facts={"ineligible_count": ineligible, "path": str(path)},
        )
    shared = intersect_acl_scopes(scopes) if scopes else default_acl
    if shared is None:
        raise ActuatorRefusal(
            (
                "Refusing MLX harness_adapter on mixed incompatible ACL scopes ("
                f"{', '.join(sorted(set(scopes)))}) in {path}."
            ),
            code="refused",
            facts={"acl_scopes": sorted(set(scopes)), "path": str(path)},
        )
    if not acl_allows_target(shared, target_acl):
        raise ActuatorRefusal(
            (
                f"Refusing MLX harness_adapter: {label} ACL {shared!r} cannot be widened to "
                f"{target_acl!r}."
            ),
            code="refused",
            facts={"data_acl_scope": shared, "target_acl_scope": target_acl},
        )
    return shared


def _load_mlx_rollout_episodes(
    source: Path | str,
    *,
    trace_format: str = "auto",
    acl_scope: str = "org",
    target_acl_scope: str | None = None,
    weight_eligible: bool = False,
    require_weight_eligible: bool = True,
    allow_public_without_flag: bool = True,
) -> tuple[list[Any], str]:
    from actuator.adapters.mlx.harness_rl import MLXRolloutEpisode
    from actuator.proxy.redact import redact_object

    try:
        default_acl = validate_acl_scope(acl_scope)
        target_acl = validate_acl_scope(target_acl_scope or default_acl)
    except ValueError as exc:
        raise ActuatorRefusal(str(exc), code="refused") from None
    path = Path(source).expanduser()
    if not path.exists():
        raise ActuatorRefusal(f"MLX rollout episode source does not exist: {path}", code="refused")
    if path.is_file() and path.suffix.lower() == ".jsonl":
        direct = []
        scopes = []
        inelig = 0
        looks_direct = False
        with path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                if not isinstance(row, Mapping):
                    continue
                if "prompt_ids" in row and "completion_ids" in row:
                    looks_direct = True
                    raw_s = row.get("acl_scope")
                    scope = (
                        default_acl
                        if (raw_s is None or not str(raw_s).strip())
                        else validate_acl_scope(str(raw_s))
                    )
                    scopes.append(scope)
                    row_elig = (
                        bool(row.get("weight_eligible"))
                        if "weight_eligible" in row
                        else bool(weight_eligible)
                    )
                    if (
                        require_weight_eligible
                        and not row_elig
                        and not (allow_public_without_flag and is_public_acl_scope(scope))
                    ):
                        inelig += 1
                    meta = (
                        redact_object(dict(row["metadata"]))
                        if isinstance(row.get("metadata"), Mapping)
                        else {}
                    )
                    if row.get("task_id") is not None and "task_id" not in meta:
                        meta["task_id"] = str(row["task_id"])
                    direct.append(
                        MLXRolloutEpisode(
                            prompt_ids=tuple(int(t) for t in (row.get("prompt_ids") or ())),
                            completion_ids=tuple(int(t) for t in (row.get("completion_ids") or ())),
                            old_logprobs=tuple(float(x) for x in (row.get("old_logprobs") or ())),
                            correctness=float(row.get("correctness", row.get("reward", 0.0))),
                            n_tool_calls=int(row.get("n_tool_calls", 0) or 0),
                            ok=bool(row.get("ok", True)),
                            infra_error=str(row["infra_error"])
                            if row.get("infra_error") is not None
                            else None,
                            guard_blocks=int(row.get("guard_blocks", 0) or 0),
                            episode_id=str(row["episode_id"])
                            if row.get("episode_id") is not None
                            else f"ep_{idx}",
                            segment_idx=int(row.get("segment_idx", 0) or 0),
                            group_id=str(row.get("group_id") or row.get("task_id") or "default"),
                            metadata=meta if isinstance(meta, dict) else {},
                        )
                    )
                elif idx == 0:
                    break
        if looks_direct:
            return direct, _check_acl_and_elig_batch(
                scopes, inelig, default_acl, target_acl, path, "episode"
            )
    from actuator.harness.traces import load_traces

    traces = load_traces(
        path, format=trace_format, acl_scope=default_acl, weight_eligible=weight_eligible
    )
    t_scopes = []
    inelig = 0
    for t in traces:
        ts = validate_acl_scope(t.acl_scope)
        t_scopes.append(ts)
        if (
            require_weight_eligible
            and not t.weight_eligible
            and not (allow_public_without_flag and is_public_acl_scope(ts))
        ):
            inelig += 1
    shared = _check_acl_and_elig_batch(t_scopes, inelig, default_acl, target_acl, path, "trace")
    eps = []
    for t in traces:
        corr = float(t.reward) if t.reward is not None else (1.0 if t.passed is True else 0.0)
        nc = sum(len(x.tool_calls) for x in t.turns)
        seg = 0
        for turn in t.turns:
            if turn.role == "assistant" and turn.prompt_token_ids and turn.token_ids:
                eps.append(
                    MLXRolloutEpisode(
                        prompt_ids=tuple(turn.prompt_token_ids),
                        completion_ids=tuple(turn.token_ids),
                        old_logprobs=tuple(turn.logprobs),
                        correctness=corr,
                        n_tool_calls=nc,
                        ok=True,
                        episode_id=t.trace_id,
                        segment_idx=seg,
                        group_id=t.task_id or t.trace_id,
                        metadata={"task_id": t.task_id} if t.task_id else {},
                    )
                )
                seg += 1
    return eps, shared


def _format_mlx_prompt_ids(
    tokenizer: Any, messages: Sequence[Mapping[str, Any]], effort: str | None
) -> list[int]:
    apply_tmpl = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_tmpl) and bool(getattr(tokenizer, "chat_template", None)):
        extra = (
            {"enable_thinking": False}
            if effort == "off"
            else ({"enable_thinking": True} if effort in ("on", "low", "medium", "high") else {})
        )
        try:
            enc = apply_tmpl(list(messages), tokenize=True, add_generation_prompt=True, **extra)
        except TypeError:
            enc = apply_tmpl(list(messages), tokenize=True, add_generation_prompt=True)
        if isinstance(enc, Mapping) and "input_ids" in enc:
            enc = enc["input_ids"]
        elif hasattr(enc, "input_ids"):
            enc = enc.input_ids
        if isinstance(enc, Sequence) and not isinstance(enc, (str, bytes)):
            seq = (
                enc[0]
                if (enc and isinstance(enc[0], Sequence) and not isinstance(enc[0], (str, bytes)))
                else enc
            )
            return [int(t) for t in seq]
    return [
        int(t)
        for t in tokenizer.encode(
            "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
            + "\nassistant: "
        )
    ]


def _collect_local_mlx_env_episodes(
    trainer: Any, env: Any, task: Any, *, cfg: Mapping[str, Any], step_idx: int
) -> list[Any]:
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    from actuator.adapters.mlx.harness_rl import (
        MLXRolloutEpisode,
        chunked_sequence_logprobs,
        collate_episodes_to_batch,
    )

    sampler = make_sampler(temp=float(cfg["temperature"]), top_p=float(cfg["top_p"]))
    trainer.model.eval()
    raw_eps: list[Any] = []
    max_turns = (
        max(1, int(getattr(env, "max_turns", 1))) if getattr(env, "multi_turn", False) else 1
    )
    task_id = str(getattr(task, "task_id", "") or f"task_{step_idx}")
    for g_idx in range(max(1, int(cfg["group_size"]))):
        st = env.reset(task)
        try:
            msgs = list(task.to_messages())
            segs = []
            n_calls = 0
            reward = 0.0
            last_txt = ""
            for t_idx in range(max_turns):
                pids = _format_mlx_prompt_ids(
                    trainer.tokenizer, msgs, cfg.get("reasoning_effort")
                ) or [trainer.pad_token_id]
                avail = int(cfg["max_seq_len"]) - len(pids)
                if avail < 1:
                    reward = float(env.score(st, last_txt, task))
                    break
                cids = []
                parts = []
                for resp in mlx_lm.stream_generate(
                    trainer.model,
                    trainer.tokenizer,
                    prompt=pids,
                    max_tokens=min(int(cfg["max_completion_tokens"]), avail),
                    sampler=sampler,
                ):
                    cids.append(int(resp.token))
                    parts.append(str(resp.text))
                last_txt = "".join(parts)
                if cids:
                    segs.append((pids, cids))
                sr = env.step(st, last_txt)
                n_calls += len(sr.tool_results or ())
                if sr.done or t_idx + 1 >= max_turns:
                    reward = float(sr.reward) if sr.done else float(env.score(st, last_txt, task))
                    break
                msgs.extend(
                    [
                        {"role": "assistant", "content": last_txt},
                        {"role": "user", "content": str(sr.observation)},
                    ]
                )
        finally:
            env.close_episode(st)
        ok = math.isfinite(reward)
        for s_i, (p_i, c_i) in enumerate(segs):
            raw_eps.append(
                MLXRolloutEpisode(
                    prompt_ids=tuple(p_i),
                    completion_ids=tuple(c_i),
                    old_logprobs=(),
                    correctness=(float(reward) if ok and s_i == len(segs) - 1 else 0.0),
                    n_tool_calls=n_calls,
                    ok=ok,
                    episode_id=f"step{step_idx}_{task_id}_g{g_idx}",
                    segment_idx=s_i,
                    group_id=task_id,
                    metadata={"task_id": task_id},
                )
            )
    if not raw_eps:
        return []
    toks, plens, slens, _ = collate_episodes_to_batch(
        raw_eps, max_seq_len=int(cfg["max_seq_len"]), pad_token_id=trainer.pad_token_id
    )
    lps, _ = chunked_sequence_logprobs(
        trainer.model,
        toks,
        plens,
        chunk_size=int(cfg["chunk_size"]),
        seq_lens=slens,
        use_checkpoint=False,
    )
    lps = mx.stop_gradient(lps)
    mx.eval(lps)
    lps_py = lps.tolist()
    return [
        MLXRolloutEpisode(
            prompt_ids=ep.prompt_ids[:pl],
            completion_ids=ep.completion_ids[: max(0, sl - pl)],
            old_logprobs=tuple(float(x) for x in lps_py[i][pl - 1 : pl - 1 + max(0, sl - pl)]),
            correctness=ep.correctness,
            n_tool_calls=ep.n_tool_calls,
            ok=ep.ok,
            infra_error=ep.infra_error,
            guard_blocks=ep.guard_blocks,
            episode_id=ep.episode_id,
            segment_idx=ep.segment_idx,
            group_id=ep.group_id,
            metadata=dict(ep.metadata),
        )
        for i, (ep, pl, sl) in enumerate(zip(raw_eps, plens, slens, strict=True))
    ]


def _enforce_mlx_split_hygiene(
    step_id: str, batches: Sequence[Sequence[Any]], split_ref: Any
) -> None:
    tr = {str(x) for x in (getattr(split_ref, "train_ids", ()) or ()) if str(x).strip()}
    held = {
        str(x)
        for x in (
            *(getattr(split_ref, "dev_ids", ()) or ()),
            *(getattr(split_ref, "test_ids", ()) or ()),
        )
        if str(x).strip()
    }
    if not tr:
        from actuator.harness.contracts import empty_split_refusal

        raise empty_split_refusal(
            split_ref, what=f"step {step_id!r} (harness_adapter)", missing="train_ids"
        )
    for batch in batches:
        for ep in batch:
            is_map = isinstance(ep, Mapping)
            meta = ep.get("metadata") if is_map else getattr(ep, "metadata", None)
            cands = [
                str(x).strip()
                for x in (
                    (ep.get("task_id") if is_map else getattr(ep, "task_id", None)),
                    meta.get("task_id") if isinstance(meta, Mapping) else None,
                    (ep.get("group_id") if is_map else getattr(ep, "group_id", None)),
                )
                if x is not None and str(x).strip()
            ]
            leaked = [c for c in cands if c in held]
            if leaked:
                raise ActuatorRefusal(
                    (
                        f"Refusing MLX harness_adapter step {step_id!r}: episode {leaked[0]!r}"
                        " intersects held-out dev/test split."
                    ),
                    code="refused",
                    facts={"step_id": step_id, "leaked_id": leaked[0]},
                )
            if not any(c in tr for c in cands):
                raise ActuatorRefusal(
                    (
                        f"Refusing MLX harness_adapter step {step_id!r}: episode "
                        f"{cands[0] if cands else '<none>'!r} is outside qualified train_ids."
                    ),
                    code="refused",
                    facts={"step_id": step_id},
                )


def _resolve_mlx_harness_setup(
    state: StepRunState, step: StepSpec, prev_ids: set[str]
) -> tuple[Any, str, str | None, str, Any, list[list[Any]], str]:
    from actuator.adapters.mlx import is_prequantized_mlx_base
    from actuator.adapters.mlx.harness_rl import MLXHarnessRLConfig
    from actuator.harness.contracts import QualifiedTaskSplit, empty_split_refusal

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ActuatorRefusal(
            "Native MLX harness_adapter RL runs on Apple Silicon Macs only.", code="refused"
        )
    if importlib.util.find_spec("mlx") is None or importlib.util.find_spec("mlx_lm") is None:
        raise ActuatorRefusal(
            (
                "Native MLX harness_adapter RL requires mlx and mlx-lm. Install with: pip "
                'install "actuator-train[mlx]"'
            ),
            code="refused",
        )
    rec = dict(step.recipe or {})
    tf = dict(rec.get("transform") or {})
    tr = dict(rec.get("training") or {})
    ta = dict(rec.get("trainer_args") or {})
    lora = dict(rec.get("lora") or {})
    env_spec = str(step.config.get("environment") or tf.get("environment") or "").strip()
    if env_spec.lower().startswith(("harbor:", "vf:")):
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (harness_adapter, engine=mlx) cannot run {env_spec!r} "
                "locally on Apple Silicon."
            ),
            code="refused",
        )
    state.assert_training_inputs_consumed(step, prev_ids, is_mlx_harness=True)
    m_ov, used_ext = state.resolve_training_model_override(step)
    eff_model = str(
        m_ov or step.config.get("model") or rec.get("model") or state.pipeline.model or ""
    ).strip()
    if not eff_model:
        raise ActuatorRefusal(
            f"Step {step.id!r} (harness_adapter, engine=mlx) requires a model.", code="refused"
        )
    margs = rec.get("model_args")
    rev = (
        str(step.config["revision"])
        if step.config.get("revision")
        else (
            str(margs["revision"]) if isinstance(margs, Mapping) and margs.get("revision") else None
        )
    )
    base_spec = _combine_model_and_revision(eff_model, rev) or eff_model
    if is_prequantized_mlx_base(
        base_spec, read_hub=not bool(step.config.get("local_files_only", False))
    ):
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (harness_adapter, engine=mlx) cannot train a portable PEFT "
                f"adapter on pre-quantized MLX base {eff_model!r}."
            ),
            code="refused",
        )
    state.pipeline_ctx.capture_initial_baseline(eff_model, revision=rev)
    target_acl = validate_acl_scope(
        str(
            step.config.get("target_acl_scope")
            or step.config.get("output_acl_scope")
            or state.pipeline.effective_acl_scope(step)
        )
    )
    acls = state.collect_input_acl_sources(step, prev_ids)
    if not used_ext and m_ov is not None and state.latest_16bit_acl:
        acls.append(("latest_16bit", state.latest_16bit_acl))
    target_acl = state.enforce_consumed_acls(step, target_acl, acls)
    raw_eff = step.config.get("reasoning_effort") or (
        "off"
        if tr.get("enable_thinking") is False
        else ("on" if tr.get("enable_thinking") is True else None)
    )
    raw_q = (
        step.config.get("quantization")
        if step.config.get("quantization") is not None
        else rec.get("quantization")
    )
    tok_m = str(
        step.config.get("token_weight_mode") or tf.get("token_weight_mode") or "uniform"
    ).strip()
    mlx_cfg = MLXHarnessRLConfig(
        model=eff_model,
        lora_rank=int(step.config.get("lora_rank", lora.get("r", 16))),
        lora_alpha=float(step.config.get("lora_alpha", lora.get("alpha", 32.0))),
        lora_layers=int(step.config.get("lora_layers", 16)),
        learning_rate=float(step.config.get("learning_rate", tr.get("learning_rate", 1e-5))),
        group_size=int(
            step.config.get(
                "group_size", step.config.get("num_generations", ta.get("num_generations", 4))
            )
        ),
        kl_beta=float(step.config.get("kl_beta", tr.get("beta", 0.04))),
        clip_eps=float(step.config.get("clip_eps", 0.2)),
        logprob_chunk_size=int(step.config.get("logprob_chunk_size", 128)),
        token_weight_mode="dr_grpo" if tok_m == "dr_grpo" else "uniform",
        efficiency_weight=float(
            step.config.get("efficiency_weight", tf.get("efficiency_weight", 0.0))
        ),
        efficiency_budget_calls=int(step.config.get("efficiency_budget_calls", 30)),
        max_seq_len=int(step.config.get("max_seq_len", tr.get("max_length", 4096))),
        max_grad_norm=float(step.config.get("max_grad_norm", 1.0)),
        seed=int(step.config.get("seed", state.pipeline.run.seed)),
        reasoning_effort=raw_eff,
        quantization=str(raw_q) if raw_q is not None else None,
    )
    split_ref = state.resolve_split_input(step) or (
        Path(str(step.config["split"])).expanduser()
        if step.config.get("split") and Path(str(step.config["split"])).expanduser().is_file()
        else None
    )
    if state.has_qualify_step and split_ref is None:
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (harness_adapter, engine=mlx) must declare qualified_split "
                "when qualify exists."
            ),
            code="refused",
        )
    if isinstance(split_ref, Path):
        split_ref = QualifiedTaskSplit.from_dict(json.loads(split_ref.read_text(encoding="utf-8")))
    if (
        split_ref is not None
        and hasattr(split_ref, "train_ids")
        and not tuple(str(x).strip() for x in (split_ref.train_ids or ()) if str(x).strip())
    ):
        raise empty_split_refusal(
            split_ref, what=f"step {step.id!r} ({step.kind})", missing="train_ids"
        )
    batches, shared_acl = _load_mlx_batches(state, step, prev_ids, mlx_cfg, target_acl, tf)
    if not batches and not env_spec.startswith("env:"):
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (harness_adapter, engine=mlx) found no tokenized rollout "
                "episodes and no env:* environment."
            ),
            code="refused",
        )
    if batches and split_ref is not None:
        _enforce_mlx_split_hygiene(step.id, batches, split_ref)
    return mlx_cfg, base_spec, rev, shared_acl, split_ref, batches, env_spec


def _load_mlx_batches(
    state: StepRunState,
    step: StepSpec,
    prev_ids: set[str],
    mlx_cfg: Any,
    target_acl: str,
    tf: Mapping[str, Any],
) -> tuple[list[list[Any]], str]:
    if state.mlx_episodes is not None:
        ep_seq = list(
            state.mlx_episodes(mlx_cfg, state.run_dir / "steps" / step.id)
            if callable(state.mlx_episodes)
            else state.mlx_episodes
        )
        return (
            [list(b) for b in ep_seq if b]
            if ep_seq and isinstance(ep_seq[0], (list, tuple))
            else ([ep_seq] if ep_seq else [])
        ), target_acl
    ep_src = (
        state.resolve_artifact_path(step, "traces", "traces")
        or state.resolve_step_dataset_input(step, prev_ids)
        or step.config.get("episodes")
        or step.config.get("traces")
        or step.config.get("dataset")
        or tf.get("dataset")
    )
    if ep_src is None or not str(ep_src).strip():
        return [], target_acl
    src_def = str(
        step.config.get("source_acl_scope")
        or step.config.get("data_acl_scope")
        or step.config.get("dataset_acl_scope")
        or target_acl
    )
    ep_list, src_acl = _load_mlx_rollout_episodes(
        str(ep_src),
        trace_format=str(step.config.get("trace_format") or "auto"),
        acl_scope=src_def,
        target_acl_scope=target_acl,
        weight_eligible=bool(step.config.get("weight_eligible", False)),
        require_weight_eligible=bool(step.config.get("require_weight_eligible", True)),
        allow_public_without_flag=bool(step.config.get("allow_public_without_flag", True)),
    )
    shared_acl = state.enforce_consumed_acls(step, target_acl, [("episodes", src_acl)])
    gsz = max(1, mlx_cfg.group_size)
    return (
        [ep_list[i : i + gsz] for i in range(0, len(ep_list), gsz)] if ep_list else []
    ), shared_acl


def _run_mlx_harness_adapter(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.adapters.mlx import MLX_WEIGHTS, _resolved_model_spec, is_prequantized_mlx_base
    from actuator.adapters.mlx._peft import (
        is_mlx_adapter_dir,
        is_peft_adapter_dir,
        mlx_to_peft_adapter,
    )
    from actuator.adapters.mlx.harness_rl import MLXHarnessGRPOTrainer
    from actuator.harness.contracts import reasoning_setting
    from actuator.recipes.blocks.train_step import _allocate_isolated_exec_dir

    mlx_cfg, base_spec, rev, shared_acl, split_ref, batches, env_spec = _resolve_mlx_harness_setup(
        state, step, state.prev_step_ids()
    )
    local_only = bool(step.config.get("local_files_only", False))
    local_base = Path(mlx_cfg.model).expanduser()
    if local_base.is_dir():
        base_dir = local_base
        pinned_spec = str(local_base)
        resolved_rev = None
        load_cfg = mlx_cfg
    else:
        if local_only:
            from huggingface_hub import snapshot_download

            repo, srev = hub_source(base_spec)
            base_dir = Path(snapshot_download(repo, revision=srev, local_files_only=True))
        else:
            from actuator.adapters.trl.methods import pinned_snapshot

            base_dir = pinned_snapshot(base_spec, MLX_WEIGHTS)
        pinned_spec, resolved_rev = _resolved_model_spec(base_spec, base_dir)
        load_cfg = replace(mlx_cfg, model=str(base_dir))
    if is_prequantized_mlx_base(str(base_dir), read_hub=False):
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (harness_adapter, engine=mlx) cannot train a portable PEFT "
                f"adapter on pre-quantized MLX base {mlx_cfg.model!r}."
            ),
            code="refused",
        )
    cur_sha = state.active_step_config_sha256.get(step.id) or _step_config_digest(
        step, state.pipeline, state=state
    )
    exec_dir = _allocate_isolated_exec_dir(step_dir)
    write_with_digest(
        exec_dir / "step_provenance.json",
        (
            json.dumps(
                {"step_config_sha256": cur_sha, "acl_scope": shared_acl}, indent=2, sort_keys=True
            )
            + "\n"
        ).encode("utf-8"),
    )
    trainer = MLXHarnessGRPOTrainer.from_pretrained(
        load_cfg,
        local_files_only=local_only,
        trust_remote_code=bool(step.config.get("trust_remote_code", False)),
    )
    rec = dict(step.recipe or {})
    rec_budget = dict(rec.get("budget") or {})
    rec_tf = dict(rec.get("transform") or {})
    rec_ta = dict(rec.get("trainer_args") or {})
    raw_max = next(
        (
            v
            for v in (
                step.config.get("max_steps"),
                step.config.get("steps"),
                rec_budget.get("max_steps"),
                rec_budget.get("steps"),
            )
            if v is not None
        ),
        None,
    )
    step_metrics: list[dict[str, Any]] = []
    if not batches:
        from actuator.probes.envs import load_environment

        local_env = load_environment(env_spec)
        tasks = list(local_env.tasks())
        if split_ref is not None:
            tr_set = {str(x) for x in (getattr(split_ref, "train_ids", ()) or ()) if str(x).strip()}
            tasks = [t for t in tasks if t.task_id in tr_set] if tr_set else tasks
        if not tasks:
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} (harness_adapter, engine=mlx): environment {env_spec!r}"
                    " produced zero eligible training tasks."
                ),
                code="refused",
            )
        env_cfg = {
            "group_size": mlx_cfg.group_size,
            "max_completion_tokens": max(
                1,
                int(
                    step.config.get("max_completion_tokens")
                    or step.config.get("max_output_tokens")
                    or rec_tf.get("max_completion_tokens")
                    or rec_ta.get("max_completion_tokens")
                    or min(256, max(16, mlx_cfg.max_seq_len // 4))
                ),
            ),
            "max_seq_len": mlx_cfg.max_seq_len,
            "chunk_size": mlx_cfg.logprob_chunk_size,
            "temperature": float(step.config.get("temperature", rec_ta.get("temperature", 0.7))),
            "top_p": float(step.config.get("top_p", rec_ta.get("top_p", 0.95))),
            "reasoning_effort": mlx_cfg.reasoning_effort,
        }
        for s_i in range(max(1, int(raw_max if raw_max is not None else len(tasks)))):
            if (state.run_dir / _STOP_SENTINEL).exists():
                break
            eps = _collect_local_mlx_env_episodes(
                trainer, local_env, tasks[s_i % len(tasks)], cfg=env_cfg, step_idx=s_i
            )
            if split_ref is not None and eps:
                _enforce_mlx_split_hygiene(step.id, [eps], split_ref)
            step_metrics.append(trainer.train_step(eps, out_dir=exec_dir).to_dict())
    else:
        for b_i in range(
            min(max(1, int(raw_max if raw_max is not None else len(batches))), len(batches))
        ):
            if (state.run_dir / _STOP_SENTINEL).exists():
                break
            step_metrics.append(trainer.train_step(batches[b_i], out_dir=exec_dir).to_dict())
    mlx_raw = trainer.save_adapter(
        exec_dir / "mlx-adapter", extra_metadata={"acl_scope": shared_acl, "engine": "mlx"}
    )
    ad_out = exec_dir / EXPORT_ADAPTER_DIR
    if is_mlx_adapter_dir(mlx_raw):
        mlx_to_peft_adapter(
            mlx_raw,
            base_dir,
            ad_out,
            base_model_id=pinned_spec,
            lora_r=mlx_cfg.lora_rank,
            lora_alpha=mlx_cfg.lora_alpha,
            lora_dropout=0.0,
            num_layers=getattr(trainer, "num_lora_layers", None),
            spec=pinned_spec,
        )
        mf = mlx_raw / "metrics.jsonl"
        if mf.is_file():
            shutil.copyfile(mf, ad_out / "metrics.jsonl")
    elif is_peft_adapter_dir(mlx_raw):
        if ad_out.exists():
            shutil.rmtree(ad_out)
        shutil.copytree(mlx_raw, ad_out)
    else:
        raise ActuatorRefusal(
            f"Step {step.id!r} (harness_adapter, engine=mlx) saved no valid adapter at {mlx_raw}.",
            code="refused",
        )
    cfg_p = ad_out / "adapter_config.json"
    if cfg_p.is_file():
        doc = json.loads(cfg_p.read_text(encoding="utf-8"))
        if isinstance(doc, dict):
            doc.update(
                acl_scope=validate_acl_scope(shared_acl),
                **(
                    {"quantization": mlx_cfg.quantization}
                    if mlx_cfg.quantization and not doc.get("quantization")
                    else {}
                ),
                **(
                    {"trained_reasoning": reasoning_setting(mlx_cfg.reasoning_effort)}
                    if "trained_reasoning" not in doc
                    else {}
                ),
            )
            _write_json_atomic(cfg_p, doc)
    state.pipeline_ctx.pin_initial_baseline(
        _extract_pinned_base_ref(
            adapter_dir=ad_out, fallback_model=pinned_spec, fallback_revision=resolved_rev or rev
        )
    )
    state.artifacts[(step.id, "mlx_adapter")] = mlx_raw
    state.record_weight_artifact(
        step, ad_out, "adapter", acl_scope=shared_acl, training_run_dir=exec_dir
    )
    state.trained_reasoning_by_step[step.id] = reasoning_setting(mlx_cfg.reasoning_effort)
    state.complete_step(
        step,
        step_dir,
        artifact_kind="adapter",
        artifact_path=ad_out,
        metrics={
            "engine": "mlx",
            "steps_completed": trainer.step_count,
            "last_step": step_metrics[-1] if step_metrics else {},
            "config": mlx_cfg.to_dict(),
        },
        detail=f"mlx harness RL ({trainer.step_count} step(s))",
    )
