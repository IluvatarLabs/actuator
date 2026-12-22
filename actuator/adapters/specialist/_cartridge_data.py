"""Cartridge config resolution, row/cache normalization, leakage-free splitting,
Top-K KL math, Ship-Gate evaluation, and RL teacher completion generation.

Zero top-level PyTorch imports.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.specialist._cartridge_contract import (
    CARTRIDGE_INSERT_POSITIONS,
    CARTRIDGE_MODES,
    DEFAULT_MIN_EVAL_ITEMS,
    DEFAULT_NUM_PREFIX_TOKENS,
    DEFAULT_RL_EXPERT_PREFIX_TOKENS,
    DEFAULT_RL_EXPERT_STEPS,
    DEFAULT_STEPS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
)
from actuator.adapters.specialist._cartridge_data_teacher import (
    _TOKENIZER_INDICATOR_FILES as _TOKENIZER_INDICATOR_FILES,
    _TeacherGenOpts as _TeacherGenOpts,
    _fill_missing_teacher_targets as _fill_missing_teacher_targets,
    _format_rl_expert_prompt as _format_rl_expert_prompt,
    _generate_teacher_completions as _generate_teacher_completions,
    _has_local_tokenizer_files as _has_local_tokenizer_files,
    _resolve_teacher_tokenizer_source as _resolve_teacher_tokenizer_source,
    _write_teacher_completions_cache as _write_teacher_completions_cache,
)
from actuator.adapters.specialist._common import gate_verdict
from actuator.adapters.specialist.policy import (
    group_split_indices,
    normalize_prompt_key,
    sha256_json,
)
from actuator.errors import ActuatorRefusal
from actuator.eval.stats import ALPHA, mcnemar_exact

logger = logging.getLogger(__name__)


def _coerce_positive_steps(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    if isinstance(raw, float):
        return int(raw) if math.isfinite(raw) and raw.is_integer() and raw > 0 else None
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped:
            try:
                fval = float(stripped)
            except ValueError:
                return None
            return int(fval) if math.isfinite(fval) and fval.is_integer() and fval > 0 else None
    return None


def _get_field(obj: Any, key: str) -> Any:
    return (
        None
        if obj is None
        else (obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None))
    )


def resolve_effective_cartridge_steps(
    recipe_or_dict: Any,
    *,
    step_config: Mapping[str, Any] | None = None,
    steps_completed: Any = None,
) -> int:
    """Single source of truth for effective cartridge step budget (zero torch)."""
    cfg_map = (
        step_config
        if isinstance(step_config, Mapping)
        else (
            _get_field(recipe_or_dict, "config")
            if isinstance(_get_field(recipe_or_dict, "config"), Mapping)
            else {}
        )
    )
    ta_map = (
        _get_field(recipe_or_dict, "trainer_args")
        if isinstance(_get_field(recipe_or_dict, "trainer_args"), Mapping)
        else {}
    )
    cfg_ta = cfg_map.get("trainer_args") if isinstance(cfg_map.get("trainer_args"), Mapping) else {}
    tf_cart = _get_field(_get_field(recipe_or_dict, "transform"), "cartridge")
    cfg_cart = cfg_map.get("cartridge") if isinstance(cfg_map.get("cartridge"), Mapping) else {}
    eff_mode = (
        str(
            ta_map.get("mode")
            or cfg_ta.get("mode")
            or _get_field(tf_cart, "mode")
            or cfg_cart.get("mode")
            or cfg_map.get("mode")
            or "context"
        )
        .strip()
        .lower()
    )
    for cand in (
        ta_map.get("steps"),
        cfg_ta.get("steps"),
        _get_field(tf_cart, "steps"),
        cfg_cart.get("steps"),
        cfg_map.get("steps"),
        cfg_map.get("max_steps"),
        _get_field(_get_field(recipe_or_dict, "budget"), "steps"),
        steps_completed,
    ):
        coerced = _coerce_positive_steps(cand)
        if coerced is not None:
            return coerced
    return DEFAULT_RL_EXPERT_STEPS if eff_mode == "rl_expert" else DEFAULT_STEPS


def _resolve_cartridge_config(recipe: Any) -> dict[str, Any]:
    transform = getattr(recipe, "transform", None)
    raw = getattr(transform, "cartridge", None)
    cfg: dict[str, Any] = {}
    raw_fields_set: set[str] | None = None
    if isinstance(raw, Mapping):
        cfg.update(dict(raw))
        raw_fields_set = set(raw.keys())
    elif raw is not None and hasattr(raw, "model_dump"):
        cfg.update(raw.model_dump(exclude_none=True))
        fs = getattr(raw, "model_fields_set", None)
        if isinstance(fs, (set, frozenset)):
            raw_fields_set = set(fs)
    if transform is not None:
        if getattr(transform, "cartridge_context_path", None) and (
            "context_file" not in cfg
            or (raw_fields_set is not None and "context_file" not in raw_fields_set)
        ):
            cfg["context_file"] = str(transform.cartridge_context_path)
        fields_set = getattr(transform, "model_fields_set", set())
        if (
            "cartridge_tokens" in fields_set
            and getattr(transform, "cartridge_tokens", None) is not None
            and (
                "num_prefix_tokens" not in cfg
                or (raw_fields_set is not None and "num_prefix_tokens" not in raw_fields_set)
            )
        ):
            cfg["num_prefix_tokens"] = int(transform.cartridge_tokens)
    ta = getattr(recipe, "trainer_args", None)
    if isinstance(ta, Mapping):
        for key in (
            "mode",
            "context_text",
            "context_file",
            "num_prefix_tokens",
            "insert_position",
            "prefix_robust_prob",
            "prefix_robust_max_tokens",
            "teacher_model",
            "teacher_completions_path",
            "batch_size",
            "grad_accum_steps",
            "warmup_ratio",
            "weight_decay",
            "optimizer",
            "max_completion_tokens",
            "enable_thinking",
            "system_prompt",
            "top_k",
            "temperature",
            "lr",
            "max_seq_len",
            "report_fraction",
            "min_eval_items",
            "strict_context",
        ):
            if key not in cfg and key in ta:
                cfg[key] = ta[key]
    mode = str(cfg.get("mode") or "context").strip().lower()
    if mode not in CARTRIDGE_MODES:
        raise ActuatorRefusal(
            f"Unsupported transform.cartridge.mode {mode!r}; expected one of {CARTRIDGE_MODES}."
        )
    cfg["mode"] = mode
    cfg["steps"] = resolve_effective_cartridge_steps(recipe)
    if cfg.get("num_prefix_tokens") is None:
        cfg["num_prefix_tokens"] = (
            DEFAULT_RL_EXPERT_PREFIX_TOKENS if mode == "rl_expert" else DEFAULT_NUM_PREFIX_TOKENS
        )
    if cfg.get("insert_position") is None:
        cfg["insert_position"] = "system_start" if mode == "rl_expert" else "prepend"
    elif str(cfg["insert_position"]) not in CARTRIDGE_INSERT_POSITIONS:
        raise ActuatorRefusal(
            (
                f"Unsupported transform.cartridge.insert_position {cfg['insert_position']!r}; "
                f"expected one of {CARTRIDGE_INSERT_POSITIONS}."
            )
        )
    if mode == "context" and str(cfg["insert_position"]) != "prepend":
        raise ActuatorRefusal(
            f"transform.cartridge.insert_position: {cfg['insert_position']!r} is not supported for mode: context "
            "(context distillation always prepends soft-prompt embeddings); use insert_position: prepend or switch to mode: rl_expert.",
            code="compat_conflict",
        )
    if cfg.get("temperature") is None:
        cfg["temperature"] = 0.0 if mode == "rl_expert" else DEFAULT_TEMPERATURE
    return cfg


def _load_context_text(cfg: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> str:
    if isinstance(cfg.get("context_text"), str) and cfg["context_text"].strip():
        return cfg["context_text"].strip()
    ctx_file = cfg.get("context_file")
    if ctx_file:
        path = Path(str(ctx_file)).expanduser()
        if not path.is_file():
            raise ActuatorRefusal(f"Cartridge context_file does not exist: {path}")
        loaded = path.read_text(encoding="utf-8").strip()
        if loaded:
            return loaded
    for row in rows:
        if isinstance(row, Mapping):
            rc = row.get("context") or row.get("context_text")
            if (isinstance(rc, str)) and (rc.strip()):
                return rc.strip()
    raise ActuatorRefusal(
        (
            "Context cartridge training requires non-empty context_text, context_file, or "
            "row 'context' field."
        )
    )


def _read_jsonl_or_json_rows(path: Path) -> list[dict[str, Any]]:
    from actuator.data.jsonl import iter_jsonl_lines

    if not path.is_file():
        raise ActuatorRefusal(f"Cartridge teacher_completions_path does not exist: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        loaded = json.loads(text)
        if not isinstance(loaded, list):
            raise ActuatorRefusal(f"Expected JSON array in {path}, got {type(loaded).__name__}.")
        return [dict(r) for r in loaded if isinstance(r, Mapping)]
    return [
        dict(obj)
        for ln in iter_jsonl_lines(text)
        if ln.strip() and isinstance((obj := json.loads(ln.strip())), Mapping)
    ]


def _clean_turns(raw_turns: Sequence[Any], *, collapse_ws: bool = False) -> list[dict[str, str]]:
    turns: list[dict[str, str]] = []
    for turn in raw_turns:
        if not isinstance(turn, Mapping):
            continue
        role = str(turn.get("role") or "user").strip().lower()
        raw_c = str(turn.get("content") or "")
        content = " ".join(raw_c.split()) if collapse_ws else raw_c.strip()
        if content:
            turns.append({"role": role, "content": content})
    return turns


def normalize_cartridge_rows(
    rows: Sequence[Mapping[str, Any]], *, allow_missing_target: bool = False
) -> list[dict[str, Any]]:
    """Normalize prompt/completion, multi-turn chat messages, or text rows for cartridge distillation."""
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        prompt = target = ""
        system_msg: str | None = None
        prompt_messages: list[dict[str, str]] | None = None
        if isinstance(row.get("messages"), list):
            cleaned = _clean_turns(row["messages"])
            if cleaned:
                if cleaned[-1]["role"] == "assistant":
                    p_msgs = cleaned[:-1]
                    target = cleaned[-1]["content"]
                elif allow_missing_target:
                    p_msgs = cleaned
                    target = ""
                else:
                    last_a = max(
                        (ti for ti, t in enumerate(cleaned) if t["role"] == "assistant"), default=-1
                    )
                    p_msgs, target = (
                        (cleaned[:last_a], cleaned[last_a]["content"])
                        if last_a >= 0
                        else (cleaned, "")
                    )
                if p_msgs:
                    prompt_messages = p_msgs
                    system_msg = next((m["content"] for m in p_msgs if m["role"] == "system"), None)
                    prompt = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in p_msgs)
        elif "prompt" in row or "question" in row or isinstance(row.get("prompt_messages"), list):
            prompt = str(row.get("prompt") or row.get("question") or "").strip()
            if isinstance(row.get("system"), str) and row["system"].strip():
                system_msg = row["system"].strip()
            if isinstance(row.get("prompt_messages"), list):
                p_msgs = _clean_turns(row["prompt_messages"])
                if p_msgs:
                    prompt_messages = p_msgs
                    if system_msg is None:
                        system_msg = next(
                            (m["content"] for m in p_msgs if m["role"] == "system"), None
                        )
                    if not prompt:
                        prompt = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in p_msgs)
            for key in ("completion", "response", "answer", "target", "output"):
                if row.get(key) is not None:
                    target = str(row[key]).strip()
                    break
        else:
            if "text" in row:
                txt = str(row.get("text") or "").strip()
                if txt:
                    target = txt

        if not target and not (allow_missing_target and (prompt or prompt_messages)):
            continue
        entry: dict[str, Any] = {
            "index": idx,
            "prompt": prompt,
            "target": target,
            "split_key": str(
                row.get("group_id")
                or row.get("split_key")
                or normalize_prompt_key(prompt or target)
            ),
        }
        if system_msg is not None:
            entry["system"] = system_msg
        if prompt_messages is not None:
            entry["prompt_messages"] = prompt_messages
        out.append(entry)
    if not out:
        raise ActuatorRefusal(
            (
                "Cartridge dataset contains 0 usable rows (expected prompt+completion, "
                "messages, or text)."
            )
        )
    return out


def _canonical_prompt_identity(row: Mapping[str, Any]) -> str:
    """Return a deterministic canonical prompt identity for exact cache matching & leakage checks."""
    turns: list[dict[str, str]] = []
    if isinstance(row.get("prompt_messages"), Sequence) and not isinstance(
        row.get("prompt_messages"), (str, bytes)
    ):
        turns = _clean_turns(row["prompt_messages"], collapse_ws=True)
    if (
        not turns
        and isinstance(row.get("messages"), Sequence)
        and not isinstance(row.get("messages"), (str, bytes))
    ):
        cleaned = _clean_turns(row["messages"], collapse_ws=True)
        turns = (cleaned[:-1] if cleaned[-1]["role"] == "assistant" else cleaned) if cleaned else []
    if not turns:
        sys_raw = row.get("system")
        if isinstance(sys_raw, str) and sys_raw.strip():
            turns.append({"role": "system", "content": " ".join(sys_raw.split())})
        prompt_norm = " ".join(str(row.get("prompt") or row.get("question") or "").split())
        if prompt_norm:
            turns.append({"role": "user", "content": prompt_norm})
    return (
        json.dumps(turns, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if turns
        else ""
    )


def _reconcile_teacher_completions_cache(
    partition_rows: Sequence[Mapping[str, Any]],
    cache_rows: Sequence[Mapping[str, Any]],
    *,
    allow_missing_target: bool,
) -> list[dict[str, Any]]:
    """Fill targets for ``partition_rows`` strictly from exact ``(split_key, prompt_id)`` matches."""
    norm_part = normalize_cartridge_rows(partition_rows, allow_missing_target=True)
    norm_cache = normalize_cartridge_rows(cache_rows, allow_missing_target=False)
    by_exact: dict[tuple[str, str], list[str]] = {}
    for crow in norm_cache:
        target = str(crow.get("target") or "").strip()
        sk = str(crow.get("split_key") or "")
        pid = _canonical_prompt_identity(crow)
        if target and sk and pid:
            by_exact.setdefault((sk, pid), []).append(target)
    for row in norm_part:
        existing = str(row.get("target") or "").strip()
        if existing:
            pool = by_exact.get((str(row.get("split_key") or ""), _canonical_prompt_identity(row)))
            if pool and (existing in pool):
                pool.remove(existing)
    out: list[dict[str, Any]] = []
    missing_indices: list[int] = []
    for idx, row in enumerate(norm_part):
        item = dict(row)
        if not str(item.get("target") or "").strip():
            pool = by_exact.get(
                (str(item.get("split_key") or ""), _canonical_prompt_identity(item))
            )
            if pool:
                item["target"] = pool.pop(0)
            else:
                missing_indices.append(idx)
        out.append(item)
    if missing_indices and not allow_missing_target:
        raise ActuatorRefusal(
            f"teacher_completions_path is missing cached completions for {len(missing_indices)} of {len(out)} partition row(s) "
            f"(first indices: {missing_indices[:10]}), and no transform.cartridge.teacher_model is configured to generate them.",
            code="missing_teacher_completion",
            facts={
                "missing_count": len(missing_indices),
                "total_rows": len(out),
                "missing_indices": missing_indices[:25],
            },
        )
    return out


def _connected_split_group_keys(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Compute transitive union-find group keys over BOTH ``split_key`` and canonical prompt."""
    n = len(rows)
    if n == 0:
        return []
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra = _find(a)
        rb = _find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    first_sk: dict[str, int] = {}
    first_pid: dict[str, int] = {}
    for idx, row in enumerate(rows):
        sk = str(row.get("split_key") or "")
        if sk:
            _union(first_sk[sk], idx) if sk in first_sk else first_sk.__setitem__(sk, idx)
        pid = _canonical_prompt_identity(row)
        if pid:
            _union(first_pid[pid], idx) if pid in first_pid else first_pid.__setitem__(pid, idx)

    comps: dict[int, list[int]] = {}
    for idx in range(n):
        comps.setdefault(_find(idx), []).append(idx)
    comp_key = {
        root: sha256_json(
            sorted(
                {f"k:{sk}" for i in members if (sk := str(rows[i].get("split_key") or ""))}
                | {f"p:{pid}" for i in members if (pid := _canonical_prompt_identity(rows[i]))}
            )
        )
        for root, members in comps.items()
    }
    return [comp_key[_find(i)] for i in range(n)]


def _assert_disjoint_split_keys(
    train_rows: Sequence[Mapping[str, Any]], report_rows: Sequence[Mapping[str, Any]]
) -> None:
    """Refuse loudly if training and held-out report rows share any ``split_key`` OR canonical prompt."""
    if not train_rows or not report_rows:
        return
    key_overlap = sorted(
        {str(r.get("split_key") or "") for r in train_rows if str(r.get("split_key") or "")}
        & {str(r.get("split_key") or "") for r in report_rows if str(r.get("split_key") or "")}
    )
    prompt_overlap = sorted(
        {pid for r in train_rows if (pid := _canonical_prompt_identity(r))}
        & {pid for r in report_rows if (pid := _canonical_prompt_identity(r))}
    )
    if key_overlap or prompt_overlap:
        reasons = (
            [f"{len(key_overlap)} overlapping split_key(s) (sample: {key_overlap[:5]})"]
            if key_overlap
            else []
        ) + (
            [
                (
                    f"{len(prompt_overlap)} overlapping prompt identity(ies) (sample: "
                    f"{prompt_overlap[:3]})"
                )
            ]
            if prompt_overlap
            else []
        )
        raise ActuatorRefusal(
            "Detected "
            + " and ".join(reasons)
            + (
                " between cartridge training rows and held-out evaluation rows. Held-out "
                "evaluation data must remain strictly disjoint from training."
            ),
            code="data_leakage",
            facts={
                "overlap_count": len(key_overlap) + len(prompt_overlap),
                "split_key_overlap_count": len(key_overlap),
                "prompt_overlap_count": len(prompt_overlap),
                "sample_keys": key_overlap[:10],
                "sample_prompts": prompt_overlap[:5],
            },
        )


def _resolve_cartridge_split(
    norm_rows: Sequence[dict[str, Any]],
    heldout_rows: Sequence[Mapping[str, Any]] | None,
    *,
    seed: int,
    report_fraction: float,
    eval_mode: str,
    prepare_heldout: Callable[[Sequence[Mapping[str, Any]]], list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str]:
    """Resolve train/report splits for both ``context`` and ``rl_expert`` cartridge runs."""
    if eval_mode == "none":
        train_rows = list(norm_rows)
        report_rows = []
        manifest = {
            "seed": seed,
            "explicit_heldout": heldout_rows is not None,
            "eval_skipped": True,
            "counts": {"train": len(train_rows), "report": 0, "total": len(train_rows)},
            "train_indices": list(range(len(train_rows))),
            "report_indices": [],
        }
    elif heldout_rows is not None:
        train_rows = list(norm_rows)
        report_rows = (
            (
                prepare_heldout(heldout_rows)
                if prepare_heldout is not None
                else normalize_cartridge_rows(heldout_rows)
            )
            if heldout_rows
            else []
        )
        if report_rows:
            _assert_disjoint_split_keys(train_rows, report_rows)
        manifest = {
            "seed": seed,
            "explicit_heldout": True,
            "counts": {
                "train": len(train_rows),
                "report": len(report_rows),
                "total": len(train_rows) + len(report_rows),
            },
            "train_indices": list(range(len(train_rows))),
            "report_indices": list(range(len(report_rows))),
        }
    else:
        split = group_split_indices(
            _connected_split_group_keys(norm_rows),
            seed=seed,
            select_fraction=0.0,
            report_fraction=report_fraction if len(norm_rows) >= 2 else 0.0,
        )
        train_rows = [norm_rows[i] for i in split["train"]]
        report_rows = [norm_rows[i] for i in split["report"]]
        if not train_rows:
            train_rows = list(norm_rows)
            report_rows = []
        _assert_disjoint_split_keys(train_rows, report_rows)
        manifest = {
            "seed": seed,
            "explicit_heldout": False,
            "counts": {
                "train": len(train_rows),
                "report": len(report_rows),
                "total": len(norm_rows),
            },
            "train_indices": split["train"],
            "report_indices": split["report"],
        }
    return train_rows, report_rows, manifest, sha256_json(manifest)


# ---------------------------------------------------------------------------
# Reference Top-K KL Math, Context Budget, and Ship-Gate
# ---------------------------------------------------------------------------


def top_k_kl_from_logits(
    teacher_logits: Sequence[float],
    student_logits: Sequence[float],
    *,
    top_k: int = DEFAULT_TOP_K,
    temperature: float = DEFAULT_TEMPERATURE,
) -> float:
    """Pure-Python reference forward Top-K KL(p_teacher || p_student) renormalized over teacher top-k."""
    if len(teacher_logits) != len(student_logits) or not teacher_logits:
        raise ValueError(
            "teacher_logits and student_logits must be non-empty sequences of equal length."
        )
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be positive finite, got {temperature!r}")
    k = max(1, min(int(top_k), len(teacher_logits)))
    scaled_t = [float(v) / float(temperature) for v in teacher_logits]
    scaled_s = [float(v) / float(temperature) for v in student_logits]
    top_idx = sorted(range(len(scaled_t)), key=lambda i: scaled_t[i], reverse=True)[:k]
    t_vals = [scaled_t[i] for i in top_idx]
    s_vals = [scaled_s[i] for i in top_idx]
    t_max = max(t_vals)
    t_exp = [math.exp(v - t_max) for v in t_vals]
    t_sum = sum(t_exp)
    t_probs = [e / t_sum for e in t_exp]
    s_max = max(s_vals)
    s_lse = s_max + math.log(sum(math.exp(v - s_max) for v in s_vals))
    return max(
        0.0,
        float(
            sum(
                p * (math.log(max(p, 1e-30)) - (sv - s_lse))
                for p, sv in zip(t_probs, s_vals, strict=True)
            )
        ),
    )


def _aggregate_paired_outcomes_by_group(
    base_vals: Sequence[float], cart_vals: Sequence[float], group_keys: Sequence[str]
) -> tuple[list[float], list[float], list[str]]:
    if not (len(base_vals) == len(cart_vals) == len(group_keys)):
        raise ValueError("base_vals, cart_vals, and group_keys must have equal length.")
    grouped: dict[str, tuple[list[float], list[float]]] = {}
    for bv, cv, gk in zip(base_vals, cart_vals, group_keys, strict=True):
        grouped.setdefault(str(gk), ([], []))
        grouped[str(gk)][0].append(float(bv))
        grouped[str(gk)][1].append(float(cv))
    agg_b = []
    agg_c = []
    keys_out = []
    for key, (bs, cs) in grouped.items():
        if any(not math.isfinite(x) for x in bs) or any(not math.isfinite(x) for x in cs):
            agg_b.append(float("nan"))
            agg_c.append(float("nan"))
        else:
            agg_b.append(sum(bs) / len(bs))
            agg_c.append(sum(cs) / len(cs))
        keys_out.append(key)
    return agg_b, agg_c, keys_out


def evaluate_cartridge_ship_gate(
    base_kls: Sequence[float],
    cartridge_kls: Sequence[float],
    *,
    group_keys: Sequence[str] | None = None,
    min_eval_items: int = DEFAULT_MIN_EVAL_ITEMS,
    min_kl_reduction: float = 0.0,
    alpha: float = ALPHA,
    strict_gate: bool = False,
) -> dict[str, Any]:
    """Emit an honest Ship-Gate verdict comparing ``base_kl`` vs ``cartridge_kl`` on held-out rows."""
    if len(base_kls) != len(cartridge_kls):
        raise ValueError("base_kls and cartridge_kls must have the same length.")
    raw_n = len(base_kls)
    eff_base, eff_cart = (
        _aggregate_paired_outcomes_by_group(base_kls, cartridge_kls, group_keys)[:2]
        if (group_keys is not None and raw_n > 0)
        else ([float(v) for v in base_kls], [float(v) for v in cartridge_kls])
    )
    n = len(eff_base)
    if n == 0:
        return {
            "status": "indeterminate",
            "verdict": "inconclusive",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "n_items": 0,
            "n_raw_items": 0,
            "base_kl": None,
            "cartridge_kl": None,
            "kl_reduction": None,
            "kl_reduction_pct": None,
            "improved_count": 0,
            "regressed_count": 0,
            "p_value": None,
            "reason": "No held-out items were evaluated; cartridge Ship-Gate is inconclusive.",
        }
    if any(
        (not math.isfinite(a)) or (not math.isfinite(b))
        for a, b in zip(eff_base, eff_cart, strict=True)
    ):
        return gate_verdict(
            "regressed",
            reason="Non-finite KL divergence detected on held-out evaluation.",
            strict_gate=strict_gate,
            metrics={
                "n_items": n,
                "n_raw_items": raw_n,
                "base_kl": None,
                "cartridge_kl": None,
                "kl_reduction": None,
                "kl_reduction_pct": None,
                "improved_count": 0,
                "regressed_count": n,
                "p_value": None,
            },
        )
    mean_b = sum(eff_base) / n
    mean_c = sum(eff_cart) / n
    red = mean_b - mean_c
    red_pct = (red / mean_b * 100.0) if mean_b > 1e-12 else 0.0
    improved = sum(1 for b, c in zip(eff_base, eff_cart, strict=True) if c < b - 1e-12)
    regressed = sum(1 for b, c in zip(eff_base, eff_cart, strict=True) if c > b + 1e-12)
    p_value = float(mcnemar_exact(gains=regressed, losses=improved)[0])
    summary = {
        "n_items": n,
        "n_raw_items": raw_n,
        "base_kl": round(mean_b, 6),
        "cartridge_kl": round(mean_c, 6),
        "kl_reduction": round(red, 6),
        "kl_reduction_pct": round(red_pct, 2),
        "improved_count": improved,
        "regressed_count": regressed,
        "ties_count": n - improved - regressed,
        "p_value": round(p_value, 6),
    }
    if n < min_eval_items:
        return {
            **summary,
            "status": "indeterminate",
            "verdict": "inconclusive",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "reason": (
                f"Only {n} held-out item(s) evaluated (< {min_eval_items} minimum); base_kl="
                f"{mean_b:.4f}, cartridge_kl={mean_c:.4f}. Marked inconclusive."
            ),
        }
    if red <= min_kl_reduction + 1e-12 or improved <= regressed:
        outcome = "regressed" if red < -1e-12 else "indeterminate"
        return gate_verdict(
            outcome,
            reason=(
                "Prefix cartridge did not reduce held-out Top-K KL enough: base_kl="
                f"{mean_b:.4f} -> cartridge_kl={mean_c:.4f} (reduction={red:.4f}, improved "
                f"{improved}/{n}, p={p_value:.4g})."
            ),
            strict_gate=strict_gate,
            metrics=summary,
        )
    if not (p_value < alpha):
        return {
            **summary,
            "status": "indeterminate",
            "verdict": "inconclusive",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "reason": (
                f"Prefix cartridge KL reduction ({mean_b:.4f} -> {mean_c:.4f}, improved "
                f"{improved}/{n}) is not statistically significant (one-sided sign-test p="
                f"{p_value:.4g} >= alpha={alpha}). Marked inconclusive."
            ),
        }
    return gate_verdict(
        "certified",
        reason=(
            f"Prefix cartridge reduced held-out Top-K KL from {mean_b:.4f} to {mean_c:.4f} "
            f"(reduction={red:.4f}, {red_pct:.1f}%, improved {improved}/{n}, p={p_value:.4g})."
        ),
        metrics=summary,
    )


def _align_teacher_and_base_logits(
    teacher_logits: Any, base_logits: Any, *, has_prompt: bool
) -> tuple[Any, Any]:
    t_len = int(len(teacher_logits))
    b_len = int(len(base_logits))
    if not has_prompt and t_len >= 2 and b_len >= 2:
        t_al = teacher_logits[1:]
        b_al = base_logits[:-1]
        n_cmp = min(int(len(t_al)), int(len(b_al)))
        return t_al[-n_cmp:], b_al[-n_cmp:]
    n_cmp = min(t_len, b_len)
    return teacher_logits[-n_cmp:], base_logits[-n_cmp:]


def _check_context_budget(
    context_token_count: int,
    max_seq_len: int,
    row_qa_lengths: Sequence[int],
    *,
    strict_context: bool = False,
) -> dict[str, Any]:
    if row_qa_lengths:
        caps = [max(1, int(max_seq_len) - int(ql)) for ql in row_qa_lengths]
        min_used = min(min(int(context_token_count), c) for c in caps)
        max_used = max(min(int(context_token_count), c) for c in caps)
    else:
        min_used = max_used = min(int(context_token_count), max(1, int(max_seq_len)))
    truncated = int(context_token_count) > min_used or int(context_token_count) > int(max_seq_len)
    warning_msg: str | None = None
    if truncated:
        warning_msg = (
            f"Cartridge context_text has {context_token_count} tokens, exceeding the available "
            f"teacher sequence window (used {min_used}..{max_used} tokens at max_seq_len={max_seq_len}); context was truncated."
        )
        if strict_context:
            raise ActuatorRefusal(
                (
                    f"{warning_msg} Increase transform.cartridge.max_seq_len or set "
                    "strict_context: false."
                ),
                code="refused",
                facts={
                    "context_token_count": int(context_token_count),
                    "context_tokens_used": int(min_used),
                    "max_seq_len": int(max_seq_len),
                },
            )
        logger.warning("%s", warning_msg)
    return {
        "context_token_count": int(context_token_count),
        "context_tokens_used": int(min_used),
        "context_tokens_used_max": int(max_used),
        "context_truncated": bool(truncated),
        "context_truncation_warning": warning_msg,
    }
