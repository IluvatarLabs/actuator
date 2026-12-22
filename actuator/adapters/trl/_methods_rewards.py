"""GRPO reward combinators, veto enforcement, teacher guidance, TRL/RM rewards, and vLLM/group checks."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import json
import logging
import math
import os
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, install_command
from actuator.recipes.schema import ApplianceRecipe, hub_source

logger = logging.getLogger(__name__)


def _peek_rubric_file_model(path_like: str | Path) -> str | None:
    """Return top-level ``model`` or ``judge_model`` declared inside a YAML/JSON rubric file."""
    path = Path(path_like).expanduser()
    if not path.is_file():
        return None
    try:
        raw_text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".yaml", ".yml"):
            import yaml

            data = yaml.safe_load(raw_text)
        else:
            try:
                data = json.loads(raw_text)
            except ValueError:
                import yaml

                data = yaml.safe_load(raw_text)
    except Exception as exc:
        logger.debug("Could not peek rubric file %s: %s", path, exc)
        return None
    if isinstance(data, Mapping):
        val = data.get("judge_model") or data.get("model")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _is_judge_or_rubric_callable(fn: Any) -> bool:
    if hasattr(fn, "judge") or hasattr(fn, "rubric_judge"):
        return True
    return (
        str(getattr(fn, "__name__", "") or "")
        .strip()
        .lower()
        .startswith(("judge_", "judge:", "rubric_", "rubric:"))
    )


def _build_rubric_judge(
    spec_obj: Any, *, mode: str | None = "veto", model: str | None = None
) -> Any:
    """Build a :class:`actuator.probes.rubrics.RubricJudge` from a dict, file path, or ``judge:`` spec."""
    from actuator.probes.rubrics import RubricCriterion, RubricJudge, RubricSpec, load_rubric_spec
    from actuator.recipes.pipeline import FlowError

    if isinstance(spec_obj, str) and spec_obj.strip().startswith("judge:"):
        from actuator.probes.judge import parse_judge_spec

        cleaned = spec_obj.strip()
        parsed = parse_judge_spec(cleaned)
        rubric_mode = "score" if mode == "score" else "veto"
        rubric_spec = RubricSpec(
            name=f"veto:{parsed.model}",
            mode=rubric_mode,
            criteria=(
                RubricCriterion(
                    name="rubric",
                    description=parsed.rubric,
                    weight=1.0,
                    blocker=(rubric_mode == "veto"),
                ),
            ),
        )
        return RubricJudge(rubric_spec, model=cleaned)

    loaded = load_rubric_spec(spec_obj)
    if mode in ("veto", "score") and loaded.mode != mode:
        loaded = dataclasses.replace(loaded, mode=mode)
    resolved_model = model
    if not resolved_model and isinstance(spec_obj, Mapping):
        resolved_model = spec_obj.get("judge_model") or spec_obj.get("model")
    if not resolved_model and isinstance(spec_obj, (str, Path)):
        resolved_model = _peek_rubric_file_model(spec_obj)
    if not isinstance(resolved_model, str) or not resolved_model.strip():
        raise FlowError(
            "transform.reward_combinator specifies a rubric without a judge model. "
            "Set judge_model in transform.reward_combinator, 'model' in the rubric spec, or top-level judge: <model>."
        )
    return RubricJudge(loaded, model=resolved_model.strip())


def _reward_weights(recipe: ApplianceRecipe, funcs: Sequence[Any]) -> list[float]:
    from actuator.probes.reward import _entries

    spec = recipe.transform.reward
    declared = [1.0 if w is None else float(w) for _e, w in _entries(str(spec))] if spec else []
    if len(declared) == len(funcs):
        return declared
    if len(declared) + 1 == len(funcs):
        return [1.0, *declared]
    return [1.0] * len(funcs)


def _resolve_combinator_judge_model(
    recipe: ApplianceRecipe,
    comb: Mapping[str, Any],
    entry_spec: Any,
    entry_map: Mapping[str, Any] | None = None,
) -> str | None:
    for candidate in (
        entry_map.get("judge_model") if isinstance(entry_map, Mapping) else None,
        entry_map.get("model") if isinstance(entry_map, Mapping) else None,
        comb.get("judge_model"),
        comb.get("model"),
        entry_spec.get("judge_model") if isinstance(entry_spec, Mapping) else None,
        entry_spec.get("model") if isinstance(entry_spec, Mapping) else None,
        recipe.judge,
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def _refuse_adding_judge(mode: str) -> None:
    from actuator.recipes.pipeline import FlowError

    raise FlowError(
        f"transform.reward_combinator mode: {mode} lets a judge's own score count toward "
        "the reward, and here a judge may only take points away (transform.rubric_mode: "
        "veto). Use mode: gate with veto_rubric, or set transform.rubric_mode: score. "
        "Nothing was trained."
    )


def _apply_gate_combinator(
    recipe: ApplianceRecipe,
    funcs: list[Any],
    dataset: Any,
    *,
    comb: Mapping[str, Any],
    judged: list[bool],
    veto: bool,
) -> tuple[list[Any], list[float] | None]:
    from actuator.probes.reward import _entries, reward_functions
    from actuator.probes.rubrics import GateReward
    from actuator.recipes.pipeline import FlowError

    weights = _reward_weights(recipe, funcs)
    primary_spec = comb.get("primary")
    primary_index: int | None = None
    primary_fn: Any = None
    if isinstance(primary_spec, str) and primary_spec.strip():
        named = primary_spec.strip()
        entries = (
            [e for e, _ in _entries(str(recipe.transform.reward))]
            if recipe.transform.reward
            else []
        )
        offset = len(funcs) - len(entries)
        if offset == 1 and named == str(recipe.transform.environment or "").strip():
            primary_index = 0
        elif offset >= 0 and named in entries:
            primary_index = offset + entries.index(named)
        else:
            primary_fn = reward_functions(named, dataset, training=True)[0][0]
    else:
        primary_index = next((i for i, j in enumerate(judged) if not j), None)
    if primary_index is not None:
        primary_fn = funcs[primary_index]
    rest = [i for i in range(len(funcs)) if i != primary_index]
    veto_spec = comb.get("veto_rubric") or comb.get("secondary")
    if primary_fn is None:
        if veto and (any(judged) or veto_spec is not None):
            raise FlowError(
                "transform.reward_combinator gates a judge behind a checker, and no reward "
                "here is a checker. Name one as reward_combinator.primary (an environment, "
                "or a reward such as env:math-verify or file.py:function), or set "
                "transform.rubric_mode: score. Nothing was trained."
            )
        return funcs, None
    if veto and _is_judge_or_rubric_callable(primary_fn):
        raise FlowError(
            f"transform.reward_combinator.primary ({primary_spec}) is a judge, and here a "
            "judge may only take points away from what a checker gives. Name a checker as "
            "primary, or set transform.rubric_mode: score. Nothing was trained."
        )
    gates: list[Any] = []
    if veto_spec is not None:
        gates.append(
            _build_rubric_judge(
                veto_spec,
                mode="veto" if veto else "score",
                model=_resolve_combinator_judge_model(recipe, comb, veto_spec),
            ).as_reward_func()
        )
    kept = rest
    if veto:
        gates.extend(funcs[i] for i in rest if judged[i])
        kept = [i for i in rest if not judged[i]]
    if not gates:
        return funcs, None
    gated = primary_fn
    for gate in gates:
        gated = GateReward(
            gated,
            gate,
            threshold=float(comb.get("threshold", 0.5)),
            mode="veto" if veto else "bonus",
            veto_threshold=float(comb.get("veto_threshold", 0.0)),
            bonus_weight=float(comb.get("bonus_weight", 0.1)),
        )
    primary_weight = weights[primary_index] if primary_index is not None else 1.0
    return [gated, *(funcs[i] for i in kept)], [primary_weight, *(weights[i] for i in kept)]


def _resolve_combinator_entry_fn(
    recipe: ApplianceRecipe,
    comb: Mapping[str, Any],
    entry: Mapping[str, Any],
    spec: Any,
    dataset: Any,
    *,
    mode: str,
    explicit_rubric_mode: str | None,
    veto: bool,
) -> Any:
    from actuator.probes.reward import reward_functions

    if isinstance(spec, Mapping) or (isinstance(spec, str) and spec.strip().startswith("judge:")):
        if veto:
            _refuse_adding_judge(mode)
        return _build_rubric_judge(
            spec,
            mode=explicit_rubric_mode,
            model=_resolve_combinator_judge_model(recipe, comb, spec, entry),
        ).as_reward_func()
    fn = reward_functions(str(spec), dataset, training=True)[0][0]
    if veto and _is_judge_or_rubric_callable(fn):
        _refuse_adding_judge(mode)
    return fn


def _apply_reward_combinator(
    recipe: ApplianceRecipe, funcs: list[Any], dataset: Any
) -> tuple[list[Any], list[float] | None]:
    """Wrap GRPO reward callables per ``reward_combinator`` and ``rubric_mode`` (veto fail-closed)."""
    from actuator.probes.rubrics import GateReward, RewardStage, SequentialReward, WeightedSumReward
    from actuator.recipes.compat import veto_requested
    from actuator.recipes.pipeline import FlowError

    combinator = recipe.transform.reward_combinator
    explicit_rubric_mode = (
        recipe.transform.rubric_mode.strip().lower()
        if isinstance(recipe.transform.rubric_mode, str) and recipe.transform.rubric_mode.strip()
        else None
    )
    has_combinator = isinstance(combinator, Mapping) and bool(combinator)
    mode = str(combinator.get("mode") or "gate").strip().lower() if has_combinator else None
    veto = veto_requested(recipe.transform)
    judged = [_is_judge_or_rubric_callable(fn) for fn in funcs]
    comb: Mapping[str, Any] = combinator if has_combinator else {}

    if mode is None:
        if not veto or not any(judged):
            return funcs, None
        weights = _reward_weights(recipe, funcs)
        primaries = [(fn, w) for fn, j, w in zip(funcs, judged, weights, strict=True) if not j]
        if not primaries:
            raise FlowError(
                "transform.rubric_mode: veto lets a judge only take points away from what a "
                "checker gives, and every reward here is a judge. Add a checker (an environment, "
                "or a transform.reward such as env:math-verify or file.py:function), or set "
                "transform.rubric_mode: score. Nothing was trained."
            )
        gated: Any = (
            primaries[0][0]
            if len(primaries) == 1
            else WeightedSumReward(primaries, normalize_weights=True)
        )
        for judge_fn in (fn for fn, j in zip(funcs, judged, strict=True) if j):
            gated = GateReward(gated, judge_fn, threshold=0.5, mode="veto")
        return [gated], [1.0]

    if mode == "gate":
        return _apply_gate_combinator(recipe, funcs, dataset, comb=comb, judged=judged, veto=veto)

    if mode == "sequential":
        stages_raw = comb.get("stages")
        if not isinstance(stages_raw, Sequence) or isinstance(stages_raw, (str, bytes)):
            return funcs, None
        stages: list[RewardStage] = []
        for idx, entry in enumerate(stages_raw):
            if not isinstance(entry, Mapping):
                continue
            fn_spec = entry.get("reward") or entry.get("rubric")
            stage_fn: Any = None
            if fn_spec is None and idx < len(funcs):
                if veto and judged[idx]:
                    _refuse_adding_judge(mode)
                stage_fn = funcs[idx]
            elif fn_spec is not None:
                stage_fn = _resolve_combinator_entry_fn(
                    recipe,
                    comb,
                    entry,
                    fn_spec,
                    dataset,
                    mode=mode,
                    explicit_rubric_mode=explicit_rubric_mode,
                    veto=veto,
                )
            if stage_fn is not None:
                stages.append(
                    RewardStage(
                        func=stage_fn,
                        name=str(entry.get("name") or ""),
                        fail_threshold=float(entry.get("threshold", 0.5)),
                    )
                )
        return ([SequentialReward(stages)], None) if stages else (funcs, None)

    if mode == "weighted_sum":
        items_raw = comb.get("rewards")
        if isinstance(items_raw, Sequence) and not isinstance(items_raw, (str, bytes)):
            weighted_items: list[tuple[Any, float]] = []
            for entry in items_raw:
                if isinstance(entry, Mapping) and (
                    entry.get("reward") is not None or entry.get("rubric") is not None
                ):
                    r_spec = entry["reward"] if entry.get("reward") is not None else entry["rubric"]
                    fn = _resolve_combinator_entry_fn(
                        recipe,
                        comb,
                        entry,
                        r_spec,
                        dataset,
                        mode=mode,
                        explicit_rubric_mode=explicit_rubric_mode,
                        veto=veto,
                    )
                    weighted_items.append((fn, float(entry.get("weight", 1.0))))
            if weighted_items:
                return [WeightedSumReward(weighted_items)], None
    return funcs, None


def _apply_reward_normalization(recipe: ApplianceRecipe, arguments: dict[str, Any]) -> None:
    norm = recipe.transform.reward_normalization
    if norm in ("group", "batch", "none"):
        arguments.setdefault("scale_rewards", norm)
    elif norm == "per_reward":
        arguments["multi_objective_aggregation"] = "normalize_then_sum"


def apply_graceful_abstention_to_rewards(
    recipe: ApplianceRecipe, funcs: Sequence[Any]
) -> list[Any]:
    """Wrap GRPO reward callables in :class:`GracefulRewardWrapper` when ``graceful_abstention=True``."""
    if not getattr(recipe.transform, "graceful_abstention", False):
        return list(funcs)
    if recipe.transform.kind != "grpo":
        raise ActuatorRefusal(
            f"transform.graceful_abstention applies only to grpo, not {recipe.transform.kind!r}.",
            code="refused",
        )
    from actuator.probes.abstention import GracefulRewardWrapper

    raw_num_gen = (recipe.trainer_args or {}).get("num_generations")
    group_size = int(raw_num_gen) if isinstance(raw_num_gen, int) and raw_num_gen > 0 else None
    return [
        fn
        if isinstance(fn, GracefulRewardWrapper)
        else GracefulRewardWrapper(fn, group_size=group_size)
        for fn in funcs
    ]


def _teacher_guidance_bonus(
    teacher_logps: Any, student_logps: Any, mask: Any, weight: float
) -> list[float]:
    import torch

    valid = mask & torch.isfinite(teacher_logps) & torch.isfinite(student_logps)
    counts = valid.sum(dim=-1)
    gaps = torch.where(valid, teacher_logps.float() - student_logps.float(), 0.0).sum(
        dim=-1
    ) / counts.clamp(min=1)
    scored = counts > 0
    values = gaps[scored]
    if values.numel() < 2 or float(values.std(unbiased=False)) <= 1e-8:
        return [0.0] * int(gaps.numel())
    z = (gaps - values.mean()) / (values.std(unbiased=False) + 1e-8)
    bonus = torch.where(scored, z.clamp(-5.0, 5.0) * float(weight), 0.0)
    return [float(v) for v in bonus.cpu().tolist()]


def _build_grpo_teacher_guidance_reward(
    recipe: ApplianceRecipe,
    policy_model: Any,
    tokenizer: Any,
    *,
    teacher_weight: float,
    teacher_model_obj: Any = None,
    trainer_ref: list[Any] | None = None,
) -> Callable[..., list[float]]:
    """Build GRPO teacher-guidance reward comparing frozen teacher vs policy token log-probs."""
    from actuator.probes.envs.base import completion_text

    teacher_ref = str(recipe.transform.teacher_model)
    max_total_len = int(recipe.trainer_settings.max_length or 2048)
    enable_thinking = recipe.trainer_settings.enable_thinking
    cached_teacher: list[Any] = [teacher_model_obj]
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    def _get_teacher(target_device: Any, target_dtype: Any) -> Any:
        if cached_teacher[0] is not None:
            return cached_teacher[0]
        from actuator.adapters.loading import loaders

        teacher_source, teacher_revision = hub_source(teacher_ref)
        loader = loaders("distill", None)[0]
        try:
            loaded = loader.from_pretrained(
                teacher_source,
                revision=teacher_revision,
                **({"dtype": target_dtype} if target_dtype is not None else {}),
            )
        except TypeError:
            loaded = loader.from_pretrained(
                teacher_source,
                revision=teacher_revision,
                **({"torch_dtype": target_dtype} if target_dtype is not None else {}),
            )
        loaded.eval()
        loaded.requires_grad_(False)
        cached_teacher[0] = loaded.to(target_device) if target_device is not None else loaded
        return cached_teacher[0]

    def _encode_prompt(prompt: Any) -> list[int]:
        if (
            isinstance(prompt, Sequence)
            and not isinstance(prompt, (str, bytes))
            and prompt
            and isinstance(prompt[0], Mapping)
            and (
                getattr(tokenizer, "chat_template", None)
                or getattr(text_tokenizer, "chat_template", None)
            )
        ):
            chat_tok = tokenizer if getattr(tokenizer, "chat_template", None) else text_tokenizer
            kw: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
            if enable_thinking is not None:
                kw["enable_thinking"] = enable_thinking
            try:
                encoded = chat_tok.apply_chat_template(list(prompt), **kw)
            except TypeError:
                kw.pop("enable_thinking", None)
                encoded = chat_tok.apply_chat_template(list(prompt), **kw)
            if isinstance(encoded, Mapping):
                encoded = encoded.get("input_ids", [])
            elif hasattr(encoded, "input_ids"):
                encoded = encoded.input_ids
            return [int(t) for t in encoded]
        return [int(t) for t in text_tokenizer.encode(str(prompt or ""), add_special_tokens=True)]

    def _completion_logps(
        m: Any,
        prompt_lists: Sequence[list[int]],
        comp_lists: Sequence[list[int]],
        *,
        pad_id: int,
        device: Any,
        torch_mod: Any,
    ) -> tuple[Any, Any]:
        kept = [
            c[: max(0, max_total_len - len(p))]
            for p, c in zip(prompt_lists, comp_lists, strict=True)
        ]
        bsz = len(kept)
        width = max((len(c) for c in kept), default=0)
        if width == 0 or bsz == 0:
            return torch_mod.zeros(
                (bsz, 1), dtype=torch_mod.float32, device=device
            ), torch_mod.zeros((bsz, 1), dtype=torch_mod.bool, device=device)
        lead = max(len(p) for p in prompt_lists)
        ids = torch_mod.full((bsz, lead + width), int(pad_id), dtype=torch_mod.long, device=device)
        attention = torch_mod.zeros((bsz, lead + width), dtype=torch_mod.long, device=device)
        mask = torch_mod.zeros((bsz, width), dtype=torch_mod.bool, device=device)
        for row, (p_ids, c_ids) in enumerate(zip(prompt_lists, kept, strict=True)):
            if p_ids:
                ids[row, lead - len(p_ids) : lead] = torch_mod.tensor(p_ids, device=device)
                attention[row, lead - len(p_ids) : lead] = 1
            if c_ids:
                ids[row, lead : lead + len(c_ids)] = torch_mod.tensor(c_ids, device=device)
                attention[row, lead : lead + len(c_ids)] = 1
                mask[row, : len(c_ids)] = bool(p_ids)
        was_training = bool(getattr(m, "training", False))
        if was_training:
            m.eval()
        try:
            with torch_mod.no_grad():
                unwrapped = m
                while hasattr(unwrapped, "module") and unwrapped.module is not unwrapped:
                    unwrapped = unwrapped.module
                base = (
                    unwrapped.get_base_model()
                    if hasattr(unwrapped, "get_base_model")
                    else unwrapped
                )
                keep = "logits_to_keep" in inspect.signature(base.forward).parameters
                logits = m(
                    input_ids=ids,
                    attention_mask=attention,
                    use_cache=False,
                    **({"logits_to_keep": width + 1} if keep else {}),
                ).logits[:, -(width + 1) : -1, :]
                taken = (
                    torch_mod.log_softmax(logits.float(), dim=-1)
                    .gather(-1, ids[:, lead:].unsqueeze(-1))
                    .squeeze(-1)
                )
        finally:
            if was_training:
                m.train()
        return torch_mod.where(mask, taken, torch_mod.zeros_like(taken)), mask

    def teacher_guidance_reward(
        completions: Sequence[Any],
        prompts: Sequence[Any] | None = None,
        completion_ids: Sequence[Sequence[int]] | None = None,
        **_columns: Any,
    ) -> list[float]:
        import torch

        if not completions:
            return []
        prompt_lists = [
            _encode_prompt(p)
            for p in (list(prompts) if prompts is not None else [""] * len(completions))
        ]
        comp_lists = (
            [[int(t) for t in ids] for ids in completion_ids]
            if completion_ids is not None
            else [
                [
                    int(t)
                    for t in text_tokenizer.encode(completion_text(c), add_special_tokens=False)
                ]
                for c in completions
            ]
        )
        pad_id = getattr(text_tokenizer, "pad_token_id", None)
        if pad_id is None:
            eos_id = getattr(text_tokenizer, "eos_token_id", 0)
            pad_id = int(eos_id[0]) if isinstance(eos_id, Sequence) and eos_id else int(eos_id or 0)
        active_policy = (
            trainer_ref[0].model
            if trainer_ref is not None and trainer_ref[0] is not None
            else policy_model
        )
        first_param = next(active_policy.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")
        dtype = first_param.dtype if first_param is not None else None
        teacher = _get_teacher(device, dtype)
        scoring = {"pad_id": int(pad_id), "device": device, "torch_mod": torch}
        student_lps, comp_mask = _completion_logps(
            active_policy, prompt_lists, comp_lists, **scoring
        )
        teacher_lps, _ = _completion_logps(teacher, prompt_lists, comp_lists, **scoring)
        return _teacher_guidance_bonus(teacher_lps, student_lps, comp_mask, teacher_weight)

    teacher_guidance_reward.__name__ = "teacher_guidance_reward"
    return teacher_guidance_reward


def _capped_sleep_vllm_mem_util(settings: Any, model: Any) -> float | None:
    from actuator.recipes.hardware import vram_limit_gib

    limit_gib = vram_limit_gib(getattr(settings, "vram_limit_gb", None))
    if limit_gib is None:
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        _, total_b = torch.cuda.mem_get_info()
        limit_b = limit_gib * (1024**3)
        if total_b <= 0 or limit_b >= total_b:
            return None
        used_b = max(torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
        model_b = (
            sum(int(p.numel()) * int(p.element_size()) for p in model.parameters())
            if model is not None and hasattr(model, "parameters")
            else 0
        )
        avail_b = max(0.0, limit_b - max(used_b, model_b) - (2.0 * (1024**3)))
        return round(min(0.3, max(0.05, avail_b / float(total_b))), 4)
    except Exception as exc:
        logger.debug("Skipping sleep-mode vLLM memory utilization cap: %s", exc)
        return None


def _vllm_arguments(recipe: ApplianceRecipe, *, model: Any = None) -> dict[str, Any]:
    """Build vLLM generation config kwargs shared by GRPO and on-policy distillation."""
    from actuator.adapters.trl.vllm_placement import (
        is_colocated_vllm,
        is_dedicated_vllm_server,
        trl_vllm_config_kwargs,
    )

    settings = recipe.trainer_settings
    if not settings.use_vllm:
        return {}
    arguments: dict[str, Any] = trl_vllm_config_kwargs(settings.use_vllm, settings.vllm_mode)
    if is_dedicated_vllm_server(settings.vllm_mode, use_vllm=True):
        arguments["vllm_server_host"] = recipe.trainer_args.get("vllm_server_host", "127.0.0.1")
        env_server = os.environ.get("ACTUATOR_VLLM_SERVER")
        if env_server and not recipe.trainer_args.get("vllm_server_base_url"):
            from actuator.adapters.trl.environments import trains_on_harness

            parsed_env = urllib.parse.urlparse(env_server)
            if parsed_env.port and (parsed_env.port != 8000 or trains_on_harness(recipe)):
                arguments["vllm_server_base_url"] = env_server
    elif is_colocated_vllm(settings.use_vllm, settings.vllm_mode):
        from actuator.adapters.trl.appliance import resolve_vllm_weight_sharing
        from actuator.adapters.trl.vllm_shared import get_shared_vllm_handle

        if model is not None and get_shared_vllm_handle(model) is not None:
            sharing = "shared"
        else:
            sharing = resolve_vllm_weight_sharing(
                recipe, config=getattr(model, "config", None), read_hub=False
            )
        if sharing == "sleep":
            arguments.setdefault("vllm_enable_sleep_mode", True)
            if "vllm_gpu_memory_utilization" not in recipe.trainer_args:
                capped = _capped_sleep_vllm_mem_util(settings, model)
                if capped is not None:
                    arguments["vllm_gpu_memory_utilization"] = capped
        elif sharing == "shared":
            arguments["vllm_enable_sleep_mode"] = False
    return arguments


def best_metric(kind: str) -> str:
    return "eval_reward" if kind == "grpo" else "eval_loss"


def vllm_unavailable(recipe: ApplianceRecipe | None = None) -> str | None:
    """Return refusal reason if vLLM cannot generate for ``recipe`` on this machine, else ``None``."""
    import importlib.util

    server = False
    if recipe is not None:
        settings = recipe.trainer_settings
        if not settings.use_vllm:
            return None
        kind = recipe.transform.kind
        if not (
            kind in ("grpo", "self_distill", "sdpo", "mopd")
            or (kind == "distill" and settings.distill_on_policy)
        ):
            return (
                f"training.use_vllm: vLLM generates the answers GRPO, self-distillation, SDPO, "
                f"MOPD, and on-policy distillation (training.distill_on_policy) sample, and this "
                f"recipe trains {kind!r}, which samples none. Switch it off."
            )
        from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server

        server = is_dedicated_vllm_server(settings.vllm_mode, use_vllm=settings.use_vllm)
    if importlib.util.find_spec("vllm") is None:
        return (
            "vLLM is not installed here. It runs on Linux with an NVIDIA GPU: install it there "
            f"with {install_command('vllm')}, or switch training.use_vllm off and transformers "
            "generates the answers."
        )
    import warnings

    from trl.import_utils import is_vllm_available

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        is_vllm_available()
    outside = [str(w.message) for w in caught if "vLLM" in str(w.message)]
    if outside:
        return f"{outside[0]} {install_command('vllm')} installs the version TRL supports."
    import torch

    if not torch.cuda.is_available():
        return (
            "torch sees no CUDA device here, and vLLM generates on NVIDIA GPUs. Switch "
            "training.use_vllm off, and transformers generates the answers."
        )
    gpus = torch.cuda.device_count()
    external_url = (
        bool(recipe.trainer_args.get("vllm_server_base_url")) if recipe is not None else False
    )
    harness_1gpu = False
    if recipe is not None:
        from actuator.adapters.trl.environments import (
            resolve_harness_runtime_options,
            trains_on_harness,
        )

        if trains_on_harness(recipe):
            harness_1gpu = (
                resolve_harness_runtime_options(recipe)["execution_mode"] != "shared_vllm_async"
            )
    if server and not external_url and not harness_1gpu and gpus < 2:
        return (
            f"training.vllm_mode: {recipe.trainer_settings.vllm_mode} runs vLLM on a GPU of its "
            f"own and trains on the others, and this machine shows {gpus}. Use vllm_mode: "
            "colocate or vllm_mode: sequential on a single GPU, or point "
            "trainer_args.vllm_server_base_url at an external vLLM server."
        )
    return None


def _four_bit_problem(recipe: ApplianceRecipe, *, read_hub: bool = True) -> tuple[str, str] | None:
    from actuator.adapters.trl.appliance import _dequantized, _stored_4bit
    from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server, is_sequential_vllm
    from actuator.recipes.hardware import vllm_4bit_unavailable

    if recipe.trainer_settings.experts_in_4bit is True:
        return (
            "training.experts_in_4bit holds 3D MoE expert weights in 4-bit parametrized form "
            "(*.parametrizations.*.original), which TRL's vLLM weight sync cannot stream into vLLM",
            "set training.experts_in_4bit: false (--no-experts-in-4bit)",
        )
    declared = recipe.quantization == "nf4"
    stored = _stored_4bit(recipe) if read_hub else _stored_4bit(recipe, read_hub=False)
    if not declared and not stored:
        return None
    if not stored:
        try:
            if _dequantized(recipe) if read_hub else _dequantized(recipe, read_hub=False):
                return None
        except (OSError, ValueError):
            pass
    is_server = is_dedicated_vllm_server(recipe.trainer_settings.vllm_mode, use_vllm=True)
    is_sequential = is_sequential_vllm(recipe.trainer_settings.vllm_mode, use_vllm=True)
    if recipe.lora is not None and is_server:
        from actuator.adapters.trl.environments import trains_on_harness

        if trains_on_harness(recipe):
            return None
    if recipe.lora is not None and is_sequential and not stored:
        return None
    cannot = vllm_4bit_unavailable(
        server=(is_server or is_sequential),
        disk_lora_sync=(is_sequential and recipe.lora is not None and not stored),
    )
    if cannot is None:
        return None
    return f"the base is held in 4 bits, and {cannot}", (
        "remove quantization: nf4" if declared else "train a checkpoint stored in 16 bits"
    )


def vllm_weights_unavailable(recipe: ApplianceRecipe, *, read_hub: bool = True) -> str | None:
    """Return refusal reason if trained weights cannot be synced into vLLM, else ``None``."""
    from actuator.adapters.trl._methods_lora import _template_tokens

    settings = recipe.trainer_settings
    if not settings.use_vllm or settings.engine == "unsloth":
        return None
    four_bit = _four_bit_problem(recipe, read_hub=read_hub)
    if four_bit is not None:
        cause, other = four_bit
    elif recipe.lora is not None and recipe.lora_args.get("trainable_token_indices"):
        cause = (
            "lora_args.trainable_token_indices trains token rows, and TRL sends them under a "
            "name vLLM's copy of the model does not have"
        )
        other = "remove lora_args.trainable_token_indices"
    elif settings.chat_template is not None:
        from transformers import AutoConfig

        local_only = {"local_files_only": True} if not read_hub else {}
        try:
            _, rows = _template_tokens(recipe, read_hub=read_hub)
            source, revision = hub_source(recipe.model)
            shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
            config = AutoConfig.from_pretrained(source, revision=revision, **local_only, **shared)
        except OSError:
            if not read_hub:
                return None
            raise
        size = config.get_text_config().vocab_size
        if rows == size:
            return None
        cause = (
            f"training.chat_template resizes the model's embeddings to {rows} rows, and "
            f"vLLM's copy of the model keeps the checkpoint's {size}, so it cannot take them"
        )
        other = "train a model that has its own chat template and remove training.chat_template"
    else:
        return None
    return (
        f"training.use_vllm: {cause}. Switch training.use_vllm off (--no-use-vllm), and "
        f"transformers generates the answers, or {other}."
    )


def trl_reward(name: str) -> Any:
    """Wrap ``trl.rewards.<name>`` so both text and chat completions are accepted."""
    import trl.rewards

    func = getattr(trl.rewards, name)

    @functools.wraps(func)
    def reward(completions: list[Any], **kwargs: Any) -> list[float | None]:
        messages = [
            [{"role": "assistant", "content": c}] if isinstance(c, str) else c for c in completions
        ]
        return func(messages, **kwargs)

    return reward


def model_reward(spec: str, *, training: bool = False) -> Any:
    """Load a reward model (``rm:<id>``) as a GRPO reward callable matching TRL scoring."""
    import torch
    from accelerate import PartialState
    from trl.data_utils import apply_chat_template, is_conversational

    from actuator.adapters.loading import loaders

    source, revision = hub_source(spec)
    models, tokenizers = loaders("reward", None)
    model = models.from_pretrained(source, revision=revision).eval()
    tokenizer = tokenizers.from_pretrained(source, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.get_text_config().pad_token_id = tokenizer.pad_token_id

    def reward(prompts: list[Any], completions: list[Any], **_: Any) -> list[float]:
        if is_conversational({"prompt": prompts[0]}):
            texts = [
                apply_chat_template({"messages": p + c}, tokenizer)["text"]
                for p, c in zip(prompts, completions, strict=True)
            ]
        else:
            texts = [p + c for p, c in zip(prompts, completions, strict=True)]
        device = PartialState().device
        if model.device != device:
            model.to(device)
        inputs = tokenizer(
            text=texts,
            return_tensors="pt",
            padding=True,
            padding_side="right",
            add_special_tokens=False,
        ).to(device)
        with torch.inference_mode():
            scores = model(**inputs).logits[:, 0].float().tolist()
        if not training:
            from actuator.adapters.trl.measure import _release

            del inputs
            model.to("cpu")
            _release(str(device))
        return scores

    reward.__name__ = Path(source).name or source
    return reward


def group_size_problem(recipe: ApplianceRecipe, processes: int) -> str | None:
    """Validate GRPO/SDPO generation group arithmetic upfront before training."""
    if recipe.transform.kind not in ("grpo", "sdpo"):
        return None
    from trl import GRPOConfig

    is_sdpo = recipe.transform.kind == "sdpo"
    settings = recipe.trainer_settings
    extra = recipe.trainer_args
    group = extra.get("num_generations", 4 if is_sdpo else GRPOConfig.num_generations)
    per_device = settings.per_device_train_batch_size
    generation = extra.get("generation_batch_size")
    steps = extra.get("steps_per_generation")
    if generation is not None and steps is not None:
        return (
            "trainer_args sets both generation_batch_size and steps_per_generation, two ways of "
            "saying how many answers one step samples, and TRL takes one of them. Keep one. Nothing was run."
        )
    if not is_sdpo and group < 2:
        return (
            f"trainer_args.num_generations is {group}: GRPO compares at least 2 answers to each "
            "prompt to learn which is better. Set it to 2 or more. Nothing was run."
        )
    if is_sdpo and group < 1:
        return (
            f"trainer_args.num_generations is {group}: SDPO needs at least 1 generation per "
            "prompt. Set it to 1 or more. Nothing was run."
        )
    if settings.select_best:
        scored = extra.get("num_generations_eval") or group
        per_eval = extra.get("per_device_eval_batch_size", GRPOConfig.per_device_eval_batch_size)
        if per_eval * processes % scored:
            return (
                f"training.select_best scores {scored} answers to each development prompt "
                "(TRL's num_generations_eval, else num_generations), so one evaluation batch "
                f"must hold whole groups of {scored}, and this run evaluates {per_eval * processes} "
                f"at a time ({per_eval} per device × {processes} process(es)). Set trainer_args: "
                f"{{per_device_eval_batch_size: N}} with N × {processes} a multiple of {scored}. Nothing was run."
            )
    whole = per_device * processes
    if generation is not None:
        if generation % whole == 0 and generation % group == 0:
            return None
        return (
            f"trainer_args.generation_batch_size is {generation}, and the answers one step samples "
            f"must be whole batches of {whole} ({per_device} per device × {processes} process(es)) and "
            f"whole groups of {group} (TRL's num_generations). Set it to a multiple of {math.lcm(whole, group)}. Nothing was run."
        )
    steps_val, per = (
        (steps, "steps_per_generation")
        if steps is not None
        else (settings.gradient_accumulation_steps, "gradient accumulation steps")
    )
    batch = whole * steps_val
    if batch % group == 0:
        return None
    other = (
        f", or trainer_args: {{num_generations: N}} with N at least 2 that divides {batch}"
        if batch >= 2
        else ""
    )
    return (
        f"GRPO compares {group} answers to each prompt (TRL's num_generations), so the answers "
        f"one step samples must be a multiple of {group}, and this run samples {batch} "
        f"({per_device} per device × {processes} process(es) × {steps_val} {per}). Set "
        f"training.per_device_train_batch_size to {group}{other}. Nothing was run."
    )
