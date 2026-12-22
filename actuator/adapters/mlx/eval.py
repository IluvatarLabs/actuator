"""Native Apple Silicon ``mlx_lm`` held-out, quantized, and serving evaluation helpers.

Imports only the standard library at module load time so ``adapters/mlx`` stays import-pure;
all ``mlx`` and ``mlx_lm`` execution runs in an isolated child process via
``python -m actuator.adapters.mlx._eval_worker``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorDefect, ActuatorRefusal, install_command

__all__ = [
    "answer_bound",
    "evaluate_heldout",
    "evaluate_pair",
    "judge_quantized_mlx",
    "plan_has_images",
    "render_row_pairs",
    "run_mlx_agent_pass",
    "run_mlx_prompts",
    "score_plan_with_backend",
    "truncate_eval_preference_pair",
]

_WORKER_MOD = "actuator.adapters.mlx._eval_worker"
_JUDGE_MLX_OPTS = frozenset({"run_kld", "long_context_prompts", "agent_spec"})


def _message_list_has_images(value: Any) -> bool:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return False
    for msg in value:
        if not isinstance(msg, Mapping):
            continue
        content = msg.get("content")
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
            for part in content:
                if isinstance(part, Mapping) and (
                    str(part.get("type") or "").strip().lower()
                    in ("image", "image_url", "input_image")
                    or part.get("image") is not None
                    or part.get("image_url") is not None
                ):
                    return True
    return False


def plan_has_images(plan: Mapping[str, Any] | None) -> bool:
    """Return True when a held-out evaluation ``plan`` carries image inputs."""
    if not isinstance(plan, Mapping):
        return False
    if plan.get("content"):
        return True
    for row in plan.get("rows") or ():
        if not isinstance(row, Mapping):
            continue
        if row.get("images") or (row.get("image") not in (None, "")):
            return True
        if any(
            _message_list_has_images(row.get(k))
            for k in ("messages", "prompt", "chosen", "rejected", "completion")
        ):
            return True
    return False


def _refuse_if_plan_has_images(plan: Mapping[str, Any]) -> None:
    if plan_has_images(plan):
        raise ActuatorRefusal(
            "Native MLX held-out evaluation scores text-only models and cannot encode "
            "image-bearing rows. Evaluate image-bearing datasets with the PyTorch/TRL "
            "measurement path instead. Nothing was measured.",
            code="mlx_images_unsupported",
            facts={"engine": "mlx", "has_images": True},
        )


def truncate_eval_preference_pair(
    chosen_full: Sequence[int],
    chosen_plen: int,
    rejected_full: Sequence[int],
    rejected_plen: int,
    max_length: int | None,
) -> tuple[list[int], list[int], int] | None:
    """Truncate a held-out preference pair using ONE shared conditioning prompt window."""
    from actuator.adapters.mlx import _truncate_preference_pair

    c_full = list(chosen_full)
    r_full = list(rejected_full)
    limit = min(
        max(0, min(int(chosen_plen), len(c_full))), max(0, min(int(rejected_plen), len(r_full)))
    )
    shared = 0
    while shared < limit and c_full[shared] == r_full[shared]:
        shared += 1
    if shared <= 0:
        return None
    res = _truncate_preference_pair(c_full[:shared], c_full, r_full, max_length)
    return None if (res is None or res[2] <= 0) else res


def answer_bound(model_path: str | Path) -> int:
    """Longest checked reply when the plan sets no bound (``generation_config.json`` or ``ANSWER_FLOOR``)."""
    from actuator.eval.heldout import ANSWER_FLOOR

    path = Path(model_path) / "generation_config.json"
    own = None
    if path.is_file():
        try:
            own = json.loads(path.read_text(encoding="utf-8")).get("max_new_tokens")
        except (OSError, ValueError):
            own = None
    return max(own if isinstance(own, int) else 0, ANSWER_FLOOR)


def render_row_pairs(row: Mapping[str, Any], metric: str) -> list[tuple[Any, Any]]:
    """Extract ``(prompt, answer)`` pairs to score for one held-out row."""
    if metric == "nll":
        if "messages" in row and isinstance(row["messages"], Sequence):
            msgs = list(row["messages"])
            return [
                (msgs[:i], [m])
                for i, m in enumerate(msgs)
                if isinstance(m, Mapping) and m.get("role") == "assistant"
            ]
        if "prompt" in row and "completion" in row:
            return [(row["prompt"], row["completion"])]
        return [("", row["text"])] if "text" in row else []
    if "chosen" in row and "rejected" in row:
        return [(row["prompt"], row["chosen"]), (row["prompt"], row["rejected"])]
    return [(row["prompt"], row["completion"])] if ("prompt" in row and "completion" in row) else []


def score_plan_with_backend(
    plan: Mapping[str, Any],
    *,
    score_pair: Callable[[Any, Any, Mapping[str, Any]], tuple[float, int]],
    generate_text: Callable[[Sequence[Mapping[str, Any]], int], tuple[list[str], list[bool]]],
    tokenize_ids: Callable[[str], list[int]] | None = None,
    default_bound: int | None = None,
    score_preference: Callable[
        [Any, Any, Any, Mapping[str, Any]], tuple[tuple[float, int], tuple[float, int]]
    ]
    | None = None,
) -> dict[str, Any]:
    """Evaluate a held-out ``plan`` using injected ``(score_pair, generate_text)`` callables."""
    _refuse_if_plan_has_images(plan)
    rows = list(plan.get("rows") or ())
    metric = str(plan.get("metric", "nll"))
    shown = rows[: int(plan.get("examples", 0) or 0)]
    from actuator.eval.heldout import ANSWER_FLOOR

    bound = int(plan.get("max_new_tokens") or default_bound or ANSWER_FLOOR)
    if metric == "reward":
        samples = int(plan.get("samples") or 1)
        expanded = [row for row in rows for _ in range(samples)]
        completions, stopped = generate_text(expanded, bound) if expanded else ([], [])
        ids = (
            [tokenize_ids(t) for t in completions]
            if tokenize_ids is not None
            else [[] for _ in completions]
        )
        return {
            "metric": metric,
            "completions": completions,
            "completion_ids": ids,
            "answers": completions[: len(shown) * samples : samples],
            "answers_eos": stopped[: len(shown) * samples : samples],
            "samples": samples,
            "scorer": "mlx_native",
        }

    values: list[float | None] = []
    if metric == "nll":
        for row in rows:
            t_lp = 0.0
            t_tok = 0
            for p, a in render_row_pairs(row, "nll"):
                lp, cnt = score_pair(p, a, row)
                t_lp = t_lp + lp
                t_tok = t_tok + cnt
            values.append(-t_lp / t_tok if t_tok > 0 else None)
    elif rows and "chosen" in rows[0]:
        for row in rows:
            (glp, gtok), (blp, btok) = (
                score_preference(row["prompt"], row["chosen"], row["rejected"], row)
                if score_preference is not None
                else (
                    score_pair(row["prompt"], row["chosen"], row),
                    score_pair(row["prompt"], row["rejected"], row),
                )
            )
            values.append(glp - blp if gtok > 0 and btok > 0 else None)
    else:
        for row in rows:
            lp, toks = score_pair(row["prompt"], row["completion"], row)
            values.append(None if toks <= 0 else (lp if row.get("label", True) else -lp))
    answers, stopped = generate_text(shown, bound) if shown else ([], [])
    return {
        "metric": metric,
        "values": values,
        "answers": answers,
        "answers_eos": stopped,
        "scorer": "mlx_native",
    }


def _raise_worker_failure(label: str, code: int, stderr: str) -> None:
    lines = stderr.strip().splitlines()
    sentence = None
    record = {}
    if lines:
        try:
            payload = json.loads(lines[-1])
            sentence = payload["refused"]
            record = payload.get("refusal") or {}
        except (ValueError, TypeError, KeyError, AttributeError):
            sentence = None
            record = {}
    if sentence is not None:
        raise ActuatorRefusal(
            sentence,
            code=record.get("code"),
            facts=record.get("facts"),
            remedies=record.get("remedies", ()),
        )
    raise ActuatorDefect(f"{label} exited {code}; stderr ends: {stderr[-2000:]}")


def _run_worker(
    mode: str,
    spec: Mapping[str, Any],
    *,
    label: str,
    work_dir: Path | None = None,
    stage_model: bool = True,
) -> dict[str, Any]:
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}

    def _exec(run_spec: dict[str, Any], wdir: Path) -> dict[str, Any]:
        prefix = f"{run_spec['stage']}_" if mode == "quant" else ""
        spec_f = wdir / f"{prefix}spec.json"
        out_f = wdir / f"{prefix}out.json"
        spec_f.write_text(json.dumps(run_spec), encoding="utf-8")
        argv = [
            sys.executable,
            "-m",
            _WORKER_MOD,
            mode,
            str(spec_f),
            str(out_f),
            *([str(wdir)] if mode == "quant" else []),
        ]
        done = subprocess.run(argv, capture_output=True, text=True, check=False, env=env)
        if done.returncode != 0:
            _raise_worker_failure(label, done.returncode, done.stderr)
        return dict(json.loads(out_f.read_text(encoding="utf-8")))

    if not stage_model and work_dir is not None:
        return _exec(dict(spec), work_dir)
    from actuator.actuators._mlx_compress import stage_mlx_compatible_source

    src_path = Path(str(spec["model"]))
    with (
        stage_mlx_compatible_source(src_path) as staged,
        tempfile.TemporaryDirectory(
            prefix=f"actuator-mlx-{mode}-", ignore_cleanup_errors=True
        ) as tmp,
    ):
        run_spec = {**spec, **({"model": str(staged)} if staged != src_path else {})}
        return _exec(run_spec, work_dir or Path(tmp))


def _is_commit_sha(value: str | None) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 40
        and all(c in "0123456789abcdefABCDEF" for c in value)
    )


def _pin_model_from_adapter(model: str, adapter_path: str | Path | None) -> str:
    if adapter_path is None:
        return model
    from actuator.recipes.schema import hub_source

    source, rev = hub_source(model)
    if Path(source).expanduser().exists() or _is_commit_sha(rev):
        return model
    cfg_path = Path(adapter_path) / "adapter_config.json"
    if not cfg_path.is_file():
        return model
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return model
    if not isinstance(cfg, dict):
        return model
    base = cfg.get("base_model_name_or_path")
    if (not isinstance(base, str)) or (not base.strip()):
        return model
    adp_src, adp_rev = hub_source(base)
    if adp_rev is None and isinstance(cfg.get("revision"), str) and cfg["revision"].strip():
        adp_rev = cfg["revision"].strip()
    return f"{source}@{adp_rev}" if (adp_src == source and adp_rev) else model


def _resolve_mlx_model(model: str | Path, *, adapter_path: str | Path | None = None) -> str:
    text = str(model)
    if Path(text).expanduser().exists():
        return str(Path(text).expanduser())
    from actuator.adapters.mlx import MLX_WEIGHTS
    from actuator.adapters.trl.methods import pinned_snapshot

    return str(pinned_snapshot(_pin_model_from_adapter(text, adapter_path), MLX_WEIGHTS))


def evaluate_heldout(
    model: str | Path, plan: Mapping[str, Any], *, adapter_path: str | Path | None = None
) -> dict[str, Any]:
    """Score a held-out ``plan`` natively in ``mlx_lm`` without loading PyTorch MPS."""
    _refuse_if_plan_has_images(plan)
    spec: dict[str, Any] = {
        "model": _resolve_mlx_model(model, adapter_path=adapter_path),
        "plan": dict(plan),
    }
    if adapter_path is not None:
        spec["adapter_path"] = str(adapter_path)
    return _run_worker("heldout", spec, label="mlx-lm native evaluation")


def evaluate_pair(
    base_model: str | Path,
    plan: Mapping[str, Any],
    *,
    trained_model: str | Path | None = None,
    adapter_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate baseline and trained models natively in ``mlx_lm``."""
    _refuse_if_plan_has_images(plan)
    if adapter_path is not None:
        res = _run_worker(
            "heldout",
            {
                "model": _resolve_mlx_model(base_model, adapter_path=adapter_path),
                "adapter_path": str(adapter_path),
                "plan": dict(plan),
                "pair_mode": True,
            },
            label="mlx-lm native evaluation",
        )
        return res["baseline"], res["trained"]
    if trained_model is None:
        raise ValueError("pass either adapter_path or trained_model to evaluate_pair")
    return evaluate_heldout(base_model, plan), evaluate_heldout(trained_model, plan)


def _validate_mlx_runtime_and_kv(kv_bits: int | None) -> int | None:
    if importlib.util.find_spec("mlx") is None or importlib.util.find_spec("mlx_lm") is None:
        raise ActuatorRefusal(
            f"MLX quantized evaluation needs mlx-lm on Apple Silicon: {install_command('mlx')}",
            code="engine_missing",
            facts={"runtime": "mlx"},
            remedies=({"command": install_command("mlx")},),
        )
    if kv_bits is not None:
        if not isinstance(kv_bits, int) or isinstance(kv_bits, bool) or kv_bits not in (4, 8):
            raise ActuatorRefusal(
                f"MLX KV-cache quantization accepts 4 or 8 bits, not {kv_bits!r}.",
                code="compat_conflict",
                facts={"runtime": "mlx", "kv_bits": kv_bits},
            )
        return int(kv_bits)
    return None


def _preflight_mlx_logit_cache(
    work_dir: Path, model_path: str | Path, texts: Sequence[str], max_tokens_per_row: int
) -> None:
    vocab_size = 131072
    cfg_path = Path(model_path) / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = {}
        sec = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        vs = sec.get("vocab_size") or cfg.get("vocab_size")
        if isinstance(vs, int) and vs > 0:
            vocab_size = vs
    est = sum(min(int(max_tokens_per_row), max(1, len(t) // 4)) for t in texts)
    if est <= 0:
        return
    need = est * vocab_size * 2
    req = need + max(need // 4, min(need, 64 << 20))
    free = shutil.disk_usage(work_dir).free
    if req > free:
        raise ActuatorRefusal(
            f"The MLX quantized comparison needs about {req / (1 << 30):.2f} GiB in {work_dir} "
            f"(vocab {vocab_size:,}), but only {free / (1 << 30):.2f} GiB is free.",
            code="disk_full",
            facts={
                "dir": str(work_dir),
                "need_gib": round(req / (1 << 30), 2),
                "free_gib": round(free / (1 << 30), 2),
                "vocab_size": vocab_size,
            },
        )


def _decode_agent_result(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    env_res = {
        str(n): (
            [bool(v) for v in blk.get("passed", ())],
            [float(s) for s in blk.get("scores", ())],
        )
        for n, blk in (raw.get("env_results") or {}).items()
    }
    return {"probe_outcomes": list(raw.get("probe_outcomes") or ()), "env_results": env_res}


def judge_quantized_mlx(
    reference_path: str | Path,
    quantized_path: str | Path,
    texts: Sequence[str],
    prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    *,
    max_tokens_per_row: int = 512,
    rollout_tokens: int = 32,
    kv_bits: int | None = None,
    speed: bool = True,
    template_kwargs: Mapping[str, Any] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Compare a quantized MLX model against a 16-bit reference in <= 2 isolated model loads."""
    bad = sorted(set(options) - _JUDGE_MLX_OPTS)
    if bad:
        raise TypeError(
            f"judge_quantized_mlx() got unexpected keyword argument(s): {', '.join(bad)}"
        )
    from actuator.actuators._mlx_compress import stage_mlx_compatible_source
    from actuator.eval.quantized import (
        MAX_KLD_CONTEXT,
        compute_rollout_divergence,
        evaluate_rollout_sanity,
    )

    norm_kv = _validate_mlx_runtime_and_kv(kv_bits)
    run_kld = bool(options.get("run_kld", True))
    lc_prompts = options.get("long_context_prompts")
    agent_spec = options.get("agent_spec")
    if run_kld and max_tokens_per_row < 2:
        raise ActuatorRefusal(f"max_tokens_per_row must be at least 2, got {max_tokens_per_row}.")
    if rollout_tokens < 1:
        raise ActuatorRefusal(f"rollout_tokens must be at least 1, got {rollout_tokens}.")
    text_list = [str(t) for t in texts if str(t).strip()]
    if run_kld and not text_list:
        raise ActuatorRefusal("The MLX quantized comparison needs at least one non-empty text.")
    prompt_list = [
        ([dict(t) for t in p if isinstance(t, Mapping)] if not isinstance(p, str) else p)
        for p in prompts
        if (p.strip() if isinstance(p, str) else bool(p))
    ]
    capped = min(int(max_tokens_per_row), MAX_KLD_CONTEXT)
    tkw = dict(template_kwargs) if template_kwargs is not None else None
    ref_res = _resolve_mlx_model(reference_path)
    q_res = _resolve_mlx_model(quantized_path)

    with (
        stage_mlx_compatible_source(Path(ref_res)) as s_ref,
        stage_mlx_compatible_source(Path(q_res)) as s_q,
        tempfile.TemporaryDirectory(
            prefix="actuator-mlx-quant-", ignore_cleanup_errors=True
        ) as tmp,
    ):
        work = Path(tmp)
        ref_mlx = str(s_ref) if s_ref != Path(ref_res) else ref_res
        q_mlx = str(s_q) if s_q != Path(q_res) else q_res
        if run_kld:
            _preflight_mlx_logit_cache(work, ref_mlx, text_list, capped)
        ref_out = _run_worker(
            "quant",
            {
                "stage": "reference",
                "model": ref_mlx,
                "run_kld": run_kld,
                "texts": text_list,
                "prompts": prompt_list,
                "max_tokens_per_row": capped,
                "rollout_tokens": int(rollout_tokens),
                "kv_bits": norm_kv,
                "template_kwargs": tkw,
                "long_context_prompts": lc_prompts,
                "agent_spec": agent_spec,
            },
            label="mlx-lm quantized comparison (reference)",
            work_dir=work,
            stage_model=False,
        )
        if run_kld and not ref_out.get("rows"):
            raise ActuatorRefusal(
                (
                    "The MLX quantized comparison found no text long enough to score (at "
                    "least 2 tokens)."
                )
            )
        (work / "ref_meta.json").write_text(json.dumps(ref_out, allow_nan=False), encoding="utf-8")
        quant_out = _run_worker(
            "quant",
            {
                "stage": "quantized",
                "model": q_mlx,
                "run_kld": run_kld,
                "prompts": prompt_list,
                "rollout_tokens": int(rollout_tokens),
                "kv_bits": norm_kv,
                "speed": bool(speed),
                "template_kwargs": ref_out.get("template_kwargs", tkw),
                "long_context_prompts": lc_prompts,
                "agent_spec": agent_spec,
            },
            label="mlx-lm quantized comparison (quantized)",
            work_dir=work,
            stage_model=False,
        )

    out: dict[str, Any] = {
        "runtime": "mlx",
        "type": quant_out.get("dtype"),
        "max_tokens_per_row": capped,
        "kv_bits": norm_kv,
        "reference_logit_cache_dtype": "float16",
        "template_kwargs": quant_out.get("template_kwargs", ref_out.get("template_kwargs", tkw)),
        "rows": int(quant_out.get("rows_scored") or 0),
    }
    if run_kld:
        vals = [
            float(quant_out[k])
            for k in ("kld_mean", "delta_ppl", "ppl_ref", "ppl_quant", "top_token_agreement")
        ]
        if not all(math.isfinite(v) for v in vals):
            raise ActuatorRefusal(
                "The MLX quantized comparison produced non-finite metrics.",
                code="runtime_failed",
                facts={"runtime": "mlx"},
            )
        out.update(
            {
                "kld_mean": vals[0],
                "delta_ppl": vals[1],
                "ppl_ref": vals[2],
                "ppl_quant": vals[3],
                "top_token_agreement": vals[4],
                "tokens_scored": int(quant_out["tokens_scored"]),
                "divergence_at_32": compute_rollout_divergence(
                    ref_out.get("rollout_tokens") or (),
                    quant_out.get("rollout_tokens") or (),
                    rollout_tokens=int(rollout_tokens),
                ),
                "sanity": evaluate_rollout_sanity(
                    ref_out.get("rollout_texts") or (),
                    quant_out.get("rollout_texts") or (),
                    eos_ref=ref_out.get("rollout_eos"),
                    eos_quant=quant_out.get("rollout_eos"),
                    rollout_tokens=int(rollout_tokens),
                ),
                "prompt_tokens_per_second": quant_out.get("prompt_tokens_per_second"),
                "generated_tokens_per_second": quant_out.get("generated_tokens_per_second"),
            }
        )
    if lc_prompts is not None:
        out["long_context_ref"], out["long_context_quant"] = (
            ref_out.get("long_context_items"),
            quant_out.get("long_context_items"),
        )
    if agent_spec is not None:
        out["agent_ref"], out["agent_quant"] = (
            _decode_agent_result(ref_out.get("agent_result")),
            _decode_agent_result(quant_out.get("agent_result")),
        )
    return out


def run_mlx_prompts(
    model_path: str | Path,
    prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    *,
    max_tokens: int = 64,
    kv_bits: int | None = None,
    template_kwargs: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run greedy generation on ``prompts`` in an isolated MLX child process under 1 GiB cache cap."""
    norm_kv = _validate_mlx_runtime_and_kv(kv_bits)
    plist = [
        [dict(t) for t in p] if isinstance(p, Sequence) and not isinstance(p, str) else str(p)
        for p in prompts
    ]
    res = _run_worker(
        "serve",
        {
            "mode": "prompts",
            "model": _resolve_mlx_model(model_path),
            "prompts": plist,
            "max_tokens": int(max_tokens),
            "kv_bits": norm_kv,
            "template_kwargs": dict(template_kwargs) if template_kwargs is not None else None,
        },
        label="mlx-lm generation child",
    )
    return list(res.get("items") or ())


def run_mlx_agent_pass(
    model_path: str | Path,
    *,
    probes: Sequence[Mapping[str, Any]],
    env_names: Sequence[str],
    max_tasks_per_env: int | None = None,
    max_tokens: int = 512,
    kv_bits: int | None = None,
    template_kwargs: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, tuple[list[bool], list[float]]]]:
    """Run one tool-call JSON + ``probes/envs`` pass inside one isolated MLX child process."""
    norm_kv = _validate_mlx_runtime_and_kv(kv_bits)
    res = _run_worker(
        "serve",
        {
            "mode": "agent_pass",
            "model": _resolve_mlx_model(model_path),
            "probes": [dict(p) for p in probes],
            "env_names": [str(n) for n in env_names],
            "max_tasks_per_env": max_tasks_per_env,
            "max_tokens": int(max_tokens),
            "kv_bits": norm_kv,
            "template_kwargs": dict(template_kwargs) if template_kwargs is not None else None,
        },
        label="mlx-lm generation child",
    )
    decoded = _decode_agent_result(res) or {"probe_outcomes": [], "env_results": {}}
    return decoded["probe_outcomes"], decoded["env_results"]
