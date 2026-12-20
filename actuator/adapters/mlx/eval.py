"""Native Apple Silicon ``mlx_lm`` held-out NLL, preference margin, and greedy generation
evaluation.

Runs evaluation directly in ``mlx_lm`` in the model's native precision (16-bit or 4-bit
``affine4``) inside an isolated child process so Apple Silicon runs never load a duplicate
float32 PyTorch MPS model that doubles unified RAM usage, and Metal memory is reclaimed cleanly
when evaluation completes.

This module imports only the standard library (plus ``huggingface_hub`` lazily via callers),
preserving the ``adapters/mlx`` import boundary: ``mlx`` and ``mlx_lm`` are imported only
inside the child evaluation runner.
"""

from __future__ import annotations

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

from actuator.errors import ActuatorDefect, ActuatorRefusal

__all__ = [
    "evaluate_heldout",
    "evaluate_pair",
    "judge_quantized_mlx",
    "render_row_pairs",
    "run_mlx_agent_pass",
    "run_mlx_prompts",
    "score_plan_with_backend",
]

def answer_bound(model_path: str | Path) -> int:
    """How long a checked reply may run when the plan sets no bound (the ``nll`` and ``margin``
    checks): the model's own longest reply (its ``generation_config.json``'s
    ``max_new_tokens``), raised to ``heldout.ANSWER_FLOOR`` where it sets less or none, the
    NVIDIA scorer's rule (``measure._heldout``), so a reply is cut where it is cut there and the
    stop check (``answers_eos``) means the same on both engines."""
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
    """Extract ``(prompt, answer)`` pairs to score for one held-out row.

    Supports all Actuator held-out row layouts:
    - ``nll`` on conversational ``messages`` (scores each assistant turn after its preceding turns),
      ``prompt``/``completion``, or plain ``text``;
    - ``margin`` on preference pairs (``chosen`` and ``rejected``) or unpaired KTO
      (``prompt``/``completion`` with boolean ``label``).
    """
    if metric == "nll":
        if "messages" in row and isinstance(row["messages"], Sequence):
            messages = list(row["messages"])
            pairs: list[tuple[Any, Any]] = []
            for idx, msg in enumerate(messages):
                if isinstance(msg, Mapping) and msg.get("role") == "assistant":
                    pairs.append((messages[:idx], [msg]))
            return pairs
        if "prompt" in row and "completion" in row:
            return [(row["prompt"], row["completion"])]
        if "text" in row:
            return [("", row["text"])]
        return []
    if "chosen" in row and "rejected" in row:
        return [(row["prompt"], row["chosen"]), (row["prompt"], row["rejected"])]
    if "prompt" in row and "completion" in row:
        return [(row["prompt"], row["completion"])]
    return []


def score_plan_with_backend(
    plan: Mapping[str, Any],
    *,
    score_pair: Callable[[Any, Any, Mapping[str, Any]], tuple[float, int]],
    generate_text: Callable[[Sequence[Mapping[str, Any]], int], tuple[list[str], list[bool]]],
    tokenize_ids: Callable[[str], list[int]] | None = None,
    default_bound: int | None = None,
) -> dict[str, Any]:
    """Evaluate a held-out ``plan`` using injected ``(score_pair, generate_text)`` callables.

    ``score_pair(prompt, answer, row)`` returns ``(sum_logprob, token_count)`` over the answer
    tokens (matching ``measure._heldout``'s sign convention: negative NLL sum).
    ``generate_text(rows, bound)`` returns each row's reply and whether it ended on the model's
    end token (``True``) or ran to ``bound`` (``False``), recorded as ``answers_eos`` as the
    NVIDIA scorer records them (``measure._heldout``), for the reply check's stop test.
    ``bound``: the plan's ``max_new_tokens``, else ``default_bound`` (:func:`answer_bound`).
    """
    rows = list(plan.get("rows") or ())
    metric = str(plan.get("metric", "nll"))
    examples = int(plan.get("examples", 0) or 0)
    shown = rows[:examples]
    from actuator.eval.heldout import ANSWER_FLOOR

    bound = int(plan.get("max_new_tokens") or default_bound or ANSWER_FLOOR)

    if metric == "reward":
        samples = int(plan.get("samples") or 1)
        expanded = [row for row in rows for _ in range(samples)]
        completions, stopped = generate_text(expanded, bound) if expanded else ([], [])
        ids = (
            [tokenize_ids(text) for text in completions]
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
            pairs = render_row_pairs(row, "nll")
            total_logp = 0.0
            total_tokens = 0
            for prompt, answer in pairs:
                logp, count = score_pair(prompt, answer, row)
                total_logp += logp
                total_tokens += count
            values.append(-total_logp / total_tokens if total_tokens > 0 else None)
    elif rows and "chosen" in rows[0]:
        for row in rows:
            good_logp, good_toks = score_pair(row["prompt"], row["chosen"], row)
            bad_logp, bad_toks = score_pair(row["prompt"], row["rejected"], row)
            values.append(good_logp - bad_logp if good_toks > 0 and bad_toks > 0 else None)
    else:
        for row in rows:
            logp, toks = score_pair(row["prompt"], row["completion"], row)
            if toks <= 0:
                values.append(None)
            else:
                values.append(logp if row.get("label", True) else -logp)

    answers, stopped = generate_text(shown, bound) if shown else ([], [])
    return {
        "metric": metric,
        "values": values,
        "answers": answers,
        "answers_eos": stopped,
        "scorer": "mlx_native",
    }


_EVAL_CHILD = """\
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.sample_utils import make_sampler


def _render_text(tokenizer, item, *, add_generation_prompt=False, tools=None, template_kwargs=None):
    if isinstance(item, str):
        return item
    if isinstance(item, list):
        if not item:
            return ""
        kwargs = dict(template_kwargs or {})
        if tools:
            kwargs["tools"] = tools
        return tokenizer.apply_chat_template(
            item,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
    return str(item)


def _common_prefix(a, b):
    idx = 0
    while idx < min(len(a), len(b)) and a[idx] == b[idx]:
        idx += 1
    return idx


def _encode_pair(tokenizer, prompt, answer, row, max_length):
    from actuator.data.rows import clean_chat_template_kwargs

    tools = row.get("tools")
    tkw = clean_chat_template_kwargs(row.get("chat_template_kwargs")) or None
    eos = getattr(tokenizer, "eos_token", "") or ""
    own = None
    # Text the chat template wrote holds its own special tokens (a Llama or Mistral template
    # writes the beginning-of-text token), so it is encoded without adding them again, as
    # mlx-lm's trainer encodes it (apply_chat_template's tokenize=True); a plain text row is
    # encoded with them, as mlx-lm's trainer encodes a text row.
    templated = not (isinstance(prompt, str) and isinstance(answer, str))
    if isinstance(prompt, list) and isinstance(answer, list):
        prompt_text = _render_text(tokenizer, prompt, add_generation_prompt=True, tools=tools, template_kwargs=tkw)
        full_text = _render_text(tokenizer, list(prompt) + list(answer), add_generation_prompt=False, tools=tools, template_kwargs=tkw)
        # Where the answer's own tokens start (measure._own_start): the first token that changes
        # when the answer is replaced by a stand-in, so what the template writes before every
        # answer (an empty thinking block) is never scored.
        role = answer[0].get("role", "assistant") if answer else "assistant"
        own = [
            tokenizer.encode(_render_text(tokenizer, list(prompt) + [{"role": role, "content": probe}], tools=tools, template_kwargs=tkw), add_special_tokens=False)
            for probe in ("A", "B")
        ]
    elif not templated:
        prompt_text = prompt
        full_text = prompt + answer + ("" if not eos or answer.endswith(eos) else eos)
    else:
        prompt_text = _render_text(tokenizer, prompt, add_generation_prompt=True, tools=tools, template_kwargs=tkw)
        ans_text = _render_text(tokenizer, answer, add_generation_prompt=False, tools=tools, template_kwargs=tkw)
        full_text = prompt_text + ans_text
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=not templated) if prompt_text else []
    full_ids = tokenizer.encode(full_text, add_special_tokens=not templated) if full_text else []
    if len(full_ids) < 2:
        return [], 0
    prompt_len = min(len(prompt_ids), len(full_ids))
    if own is not None:
        # From where the prompt and the full rendering part (a template may render the prompt
        # alone differently, as Mistral's places the system prompt only in a final user turn),
        # moved on past what the template writes before every answer: measure._own_start.
        prompt_len = max(
            _common_prefix(prompt_ids, full_ids),
            min(_common_prefix(full_ids, probe) for probe in own),
        )
    if max_length and len(full_ids) > max_length:
        cut = len(full_ids) - max_length
        full_ids = full_ids[cut:]
        prompt_len = max(0, prompt_len - cut)
    return full_ids, prompt_len


def _score_pair_mlx(model, tokenizer, prompt, answer, row, max_length):
    full_ids, prompt_len = _encode_pair(tokenizer, prompt, answer, row, max_length)
    if len(full_ids) < 2 or prompt_len >= len(full_ids):
        return 0.0, 0
    inp = mx.array([full_ids[:-1]], dtype=mx.int32)
    targets = mx.array(full_ids[1:], dtype=mx.int32)
    logits = model(inp)[0].astype(mx.float32)
    start = max(prompt_len - 1, 0)
    ans_logits = logits[start:]
    ans_targets = targets[start:]
    if ans_targets.shape[0] == 0:
        return 0.0, 0
    lse = mx.logsumexp(ans_logits, axis=-1)
    picked = mx.take_along_axis(ans_logits, ans_targets[:, None], axis=-1).squeeze(-1)
    logp = mx.sum(picked - lse)
    mx.eval(logp)
    val = float(logp.item())
    return val, int(ans_targets.shape[0])


def _question_prompt(tokenizer, row):
    from actuator.data.rows import clean_chat_template_kwargs

    tools = row.get("tools")
    tkw = clean_chat_template_kwargs(row.get("chat_template_kwargs")) or None
    if "messages" in row and isinstance(row["messages"], list):
        msgs = list(row["messages"])
        while msgs and msgs[-1].get("role") == "assistant":
            msgs.pop()
        if not msgs:
            return ""
        return _render_text(tokenizer, msgs, add_generation_prompt=True, tools=tools, template_kwargs=tkw)
    if "prompt" in row:
        return _render_text(tokenizer, row["prompt"], add_generation_prompt=True, tools=tools, template_kwargs=tkw)
    return ""


def _generate_mlx(model, tokenizer, rows, max_tokens, context=None):
    # Each reply and whether it ended on one of the model's end tokens ("stop") or ran to
    # max_tokens ("length"): mlx-lm's own finish_reason. No reply runs past what the model's
    # context leaves after its prompt (measure.greedy's rule). Multiple prompts decode together
    # via mlx_lm's BatchGenerator (capped at batch 8 to bound KV memory) so Apple Silicon unified
    # memory reads weights once per decode step instead of once per prompt.
    sampler = make_sampler(temp=0.0)
    out = [""] * len(rows)
    stopped = [True] * len(rows)
    active = []
    bos = getattr(tokenizer, "bos_token", None)
    for idx, row in enumerate(rows):
        prompt_text = _question_prompt(tokenizer, row)
        if not prompt_text:
            continue
        ids = tokenizer.encode(
            prompt_text, add_special_tokens=bos is None or not prompt_text.startswith(bos)
        )
        room = min(max_tokens, context - len(ids)) if context else max_tokens
        if room <= 0:  # the prompt fills the context: an empty answer, as measure.greedy gives
            stopped[idx] = False
            continue
        active.append((idx, prompt_text, ids, room))

    if len(active) > 1:
        try:
            from mlx_lm.generate import BatchGenerator
        except Exception:
            BatchGenerator = None
        if BatchGenerator is not None:
            eos_ids = list(getattr(tokenizer, "eos_token_ids", None) or ())
            if not eos_ids:
                single_eos = getattr(tokenizer, "eos_token_id", None)
                if isinstance(single_eos, int):
                    eos_ids = [single_eos]
            batch_cap = min(8, len(active))
            gen = BatchGenerator(
                model,
                stop_tokens=[[t] for t in eos_ids],
                sampler=sampler,
                completion_batch_size=batch_cap,
                prefill_batch_size=batch_cap,
            )
            try:
                uids = gen.insert([item[2] for item in active], [item[3] for item in active])
                tok_lists = {uid: [] for uid in uids}
                reasons = {uid: None for uid in uids}
                while responses := gen.next_generated():
                    for resp in responses:
                        if resp.finish_reason is not None:
                            reasons[resp.uid] = resp.finish_reason
                        if resp.finish_reason != "stop":
                            tok_lists[resp.uid].append(resp.token)
            finally:
                gen.close()
            for (idx, _pt, _ids, _room), uid in zip(active, uids):
                out[idx] = tokenizer.decode(tok_lists[uid])
                stopped[idx] = reasons[uid] == "stop"
            return out, stopped

    for idx, prompt_text, _ids, room in active:
        text, reason = "", None
        for response in mlx_lm.stream_generate(
            model,
            tokenizer,
            prompt=prompt_text,
            max_tokens=room,
            sampler=sampler,
        ):
            text += response.text
            reason = response.finish_reason
        out[idx] = text
        stopped[idx] = reason == "stop"
    return out, stopped


def _context(model_path):
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.is_file():
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = cfg.get("text_config") or cfg
    value = cfg.get("max_position_embeddings")
    return value if isinstance(value, int) and value > 0 else None


def _detect_dtype(model_path):
    cfg_path = Path(model_path) / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(cfg.get("quantization"), dict):
            bits = cfg["quantization"].get("bits", 4)
            mode = cfg["quantization"].get("mode", "affine")
            return f"{mode}{bits}"
        return str(cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16")
    return "bfloat16"


def _run_one(model, tokenizer, plan, dtype_name, model_path):
    from actuator.adapters.mlx.eval import answer_bound, score_plan_with_backend

    max_length = int(plan.get("max_length") or 2048)
    heldout = score_plan_with_backend(
        plan,
        score_pair=lambda p, a, r: _score_pair_mlx(model, tokenizer, p, a, r, max_length),
        generate_text=lambda rs, bound: _generate_mlx(model, tokenizer, rs, bound, _context(model_path)),
        # A reply's own tokens, with no beginning-of-text token added: the general engine's
        # completion_ids (measure.py, add_special_tokens=False), the reward functions' input.
        tokenize_ids=lambda text: list(tokenizer.encode(text, add_special_tokens=False)),
        default_bound=answer_bound(model_path),
    )
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return {
        "heldout": heldout,
        "numerics": {"device": "mps", "engine": "mlx", "dtype": dtype_name},
    }


def main():
    spec_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    model_path = spec["model"]
    adapter_path = spec.get("adapter_path")
    plan = spec["plan"]
    pair_mode = bool(spec.get("pair_mode"))
    dtype_name = _detect_dtype(model_path)
    if pair_mode and adapter_path:
        from mlx_lm.tuner.utils import load_adapters

        base_model, tokenizer = mlx_lm.load(model_path)
        baseline = _run_one(base_model, tokenizer, plan, dtype_name, model_path)
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        load_adapters(base_model, adapter_path)
        base_model.eval()
        trained = _run_one(base_model, tokenizer, plan, dtype_name, model_path)
        result = {"baseline": baseline, "trained": trained}
    else:
        kwargs = {"adapter_path": adapter_path} if adapter_path else {}
        model, tokenizer = mlx_lm.load(model_path, **kwargs)
        result = _run_one(model, tokenizer, plan, dtype_name, model_path)
    out_path.write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        from actuator.errors import plain_error, refusal_record

        sentence = plain_error(exc)
        if sentence is None:
            raise
        print(json.dumps({"refused": sentence, "refusal": refusal_record(exc)}), file=sys.stderr)
        sys.exit(2)
"""


def _run_eval_child(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Execute :data:`_EVAL_CHILD` in a fresh Python child process and return parsed JSON."""
    from actuator.actuators._mlx_compress import stage_mlx_compatible_source

    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    raw_model = str(spec["model"])
    src_path = Path(raw_model)
    with (
        stage_mlx_compatible_source(src_path) as staged_model,
        tempfile.TemporaryDirectory(
            prefix="actuator-mlx-eval-", ignore_cleanup_errors=True
        ) as tmp,
    ):
        work = Path(tmp)
        spec_file = work / "spec.json"
        out_file = work / "out.json"
        run_spec = dict(spec)
        if staged_model != src_path:
            run_spec["model"] = str(staged_model)
        spec_file.write_text(json.dumps(run_spec), encoding="utf-8")
        done = subprocess.run(
            [sys.executable, "-c", _EVAL_CHILD, str(spec_file), str(out_file)],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        if done.returncode != 0:
            lines = done.stderr.strip().splitlines()
            try:
                payload = json.loads(lines[-1]) if lines else {}
                sentence = payload["refused"]
                record = payload.get("refusal") or {}
            except (ValueError, TypeError, KeyError, AttributeError):
                sentence, record = None, {}
            if sentence is not None:
                raise ActuatorRefusal(
                    sentence,
                    code=record.get("code"),
                    facts=record.get("facts"),
                    remedies=record.get("remedies", ()),
                )
            raise ActuatorDefect(
                f"mlx-lm native evaluation exited {done.returncode}; stderr ends: "
                f"{done.stderr[-2000:]}"
            )
        return dict(json.loads(out_file.read_text(encoding="utf-8")))


def _resolve_mlx_model(model: str | Path) -> str:
    """Resolve a local path or ``owner/repo[@revision]`` Hub pin to a path ``mlx_lm.load`` accepts."""
    text = str(model)
    local = Path(text).expanduser()
    if local.exists():
        return str(local)
    from actuator.adapters.mlx import MLX_WEIGHTS
    from actuator.adapters.trl.methods import pinned_snapshot

    return str(pinned_snapshot(text, MLX_WEIGHTS))


def evaluate_heldout(
    model: str | Path,
    plan: Mapping[str, Any],
    *,
    adapter_path: str | Path | None = None,
) -> dict[str, Any]:
    """Score a held-out ``plan`` natively in ``mlx_lm`` without loading PyTorch MPS."""
    spec: dict[str, Any] = {
        "model": _resolve_mlx_model(model),
        "plan": dict(plan),
    }
    if adapter_path is not None:
        spec["adapter_path"] = str(adapter_path)
    return _run_eval_child(spec)


def evaluate_pair(
    base_model: str | Path,
    plan: Mapping[str, Any],
    *,
    trained_model: str | Path | None = None,
    adapter_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate baseline and trained models natively in ``mlx_lm``.

    When ``adapter_path`` is supplied (no merged weights required), scores the untouched base
    and the adapter-applied model sequentially in one isolated MLX process. When
    ``trained_model`` is a fused directory, scores each in its own isolated MLX process so
    Metal unified memory is fully released between runs.
    """
    if adapter_path is not None:
        result = _run_eval_child(
            {
                "model": _resolve_mlx_model(base_model),
                "adapter_path": str(adapter_path),
                "plan": dict(plan),
                "pair_mode": True,
            }
        )
        return result["baseline"], result["trained"]
    if trained_model is None:
        raise ValueError("pass either adapter_path or trained_model to evaluate_pair")
    baseline = evaluate_heldout(base_model, plan)
    trained = evaluate_heldout(trained_model, plan)
    return baseline, trained


_QUANT_CHILD = """\
import json
import math
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx_lm.sample_utils import make_sampler

from actuator.errors import ActuatorRefusal


def _detect_dtype(model_path):
    # mxfp4, nvfp4 and mxfp8 name their own bits; affine names each width its layers use, so
    # a mixed model (mixed_4_6, dynamic-quant) reads affine4/6 rather than its default width.
    cfg_path = Path(model_path) / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        q = cfg.get("quantization")
        if not isinstance(q, dict):
            qc = cfg.get("quantization_config")
            q = qc if isinstance(qc, dict) and "bits" in qc else None
        if isinstance(q, dict):
            mode = str(q.get("mode", "affine"))
            if mode != "affine":
                return mode
            widths = {int(q.get("bits", 4))}
            widths.update(
                int(v["bits"]) for v in q.values() if isinstance(v, dict) and isinstance(v.get("bits"), int)
            )
            return "affine" + "/".join(str(b) for b in sorted(widths))
        return str(cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16")
    return "bfloat16"


def _context(model_path):
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.is_file():
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = cfg.get("text_config") or cfg
    value = cfg.get("max_position_embeddings")
    return value if isinstance(value, int) and value > 0 else None


def _vocab_size(model_path, tokenizer):
    cfg_path = Path(model_path) / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
            vs = text_cfg.get("vocab_size") or cfg.get("vocab_size")
            if isinstance(vs, int) and vs > 0:
                return vs
        except (OSError, ValueError):
            pass
    vs = getattr(tokenizer, "vocab_size", None)
    if isinstance(vs, int) and vs > 0:
        return vs
    try:
        length = len(tokenizer)
        if isinstance(length, int) and length > 0:
            return length
    except TypeError:
        pass
    return 131072


def _preflight_disk(work_dir, total_tokens, vocab_size):
    if total_tokens <= 0 or vocab_size <= 0:
        return
    need_bytes = int(total_tokens) * int(vocab_size) * 2
    margin = max(need_bytes // 4, min(need_bytes, 64 << 20))
    required = need_bytes + margin
    try:
        free_bytes = shutil.disk_usage(work_dir).free
    except OSError:
        return
    if required > free_bytes:
        need_gib = required / (1 << 30)
        free_gib = free_bytes / (1 << 30)
        raise ActuatorRefusal(
            f"The MLX quantized comparison needs about {need_gib:.2f} GiB of temporary disk "
            f"space in {work_dir} to cache float16 reference logits for {total_tokens:,} tokens "
            f"(vocab {vocab_size:,}), but only {free_gib:.2f} GiB is free. Free disk space or "
            f"lower --context and try again.",
            code="disk_full",
            facts={
                "dir": str(work_dir),
                "need_gib": round(need_gib, 2),
                "free_gib": round(free_gib, 2),
                "tokens": int(total_tokens),
                "vocab_size": int(vocab_size),
            },
        )


def _eos_ids(tokenizer):
    eos = list(getattr(tokenizer, "eos_token_ids", None) or ())
    if not eos:
        single = getattr(tokenizer, "eos_token_id", None)
        if isinstance(single, int):
            eos = [single]
    return eos


def _resolve_template_kwargs(tokenizer, prompts, texts, template_kwargs):
    if template_kwargs is not None:
        return dict(template_kwargs)
    if not any(isinstance(p, list) for p in prompts):
        return None
    tpl = getattr(tokenizer, "chat_template", None)
    if isinstance(tpl, dict):
        tpl = tpl.get("default")
    if not tpl:
        return None
    supports_thinking = False
    try:
        from actuator.adapters.trl.appliance import reads_thinking

        supports_thinking = reads_thinking(tpl)
    except Exception:
        supports_thinking = "enable_thinking" in str(tpl)
    if not supports_thinking:
        return None
    has_think_tags = any("<think>" in str(t) for t in texts) or any(
        isinstance(p, list) and any("<think>" in str(m.get("content", "")) for m in p if isinstance(m, dict))
        for p in prompts
    )
    return {"enable_thinking": False} if not has_think_tags else None


def _render_rollout_prompt(tokenizer, prompt, template_kwargs=None):
    if isinstance(prompt, str):
        return prompt, False
    if isinstance(prompt, list):
        if not prompt:
            return "", False
        if getattr(tokenizer, "chat_template", None) is not None and hasattr(
            tokenizer, "apply_chat_template"
        ):
            kwargs = dict(template_kwargs or {})
            try:
                return (
                    str(
                        tokenizer.apply_chat_template(
                            prompt,
                            tokenize=False,
                            add_generation_prompt=True,
                            **kwargs,
                        )
                    ),
                    True,
                )
            except TypeError:
                return (
                    str(
                        tokenizer.apply_chat_template(
                            prompt,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    ),
                    True,
                )
        return (
            "\\n".join(
                str(m.get("content", ""))
                for m in prompt
                if isinstance(m, dict) and str(m.get("content", "")).strip()
            ),
            False,
        )
    return str(prompt or ""), False


def _rollout_mlx(
    model,
    tokenizer,
    prompts,
    rollout_tokens,
    *,
    kv_bits=None,
    use_batch=True,
    context=None,
    speed=False,
    template_kwargs=None,
):
    sampler = make_sampler(temp=0.0)
    n = len(prompts)
    token_seqs = [[] for _ in range(n)]
    texts = [""] * n
    stopped = [True] * n
    active = []
    bos = getattr(tokenizer, "bos_token", None)
    for idx, prompt in enumerate(prompts):
        text, templated = _render_rollout_prompt(tokenizer, prompt, template_kwargs=template_kwargs)
        if not text:
            continue
        add_special = (not templated) and (bos is None or not text.startswith(bos))
        ids = tokenizer.encode(text, add_special_tokens=add_special)
        room = min(rollout_tokens, context - len(ids)) if context else rollout_tokens
        if room <= 0:
            stopped[idx] = False
            continue
        active.append((idx, text, ids, room))

    prompt_tps_samples = []
    gen_tps_samples = []

    if use_batch and kv_bits is None and len(active) > 1:
        try:
            from mlx_lm.generate import BatchGenerator
        except Exception:
            BatchGenerator = None
        if BatchGenerator is not None:
            eos = _eos_ids(tokenizer)
            batch_cap = min(8, len(active))
            gen = BatchGenerator(
                model,
                stop_tokens=[[t] for t in eos],
                sampler=sampler,
                completion_batch_size=batch_cap,
                prefill_batch_size=batch_cap,
            )
            try:
                uids = gen.insert([item[2] for item in active], [item[3] for item in active])
                tok_lists = {uid: [] for uid in uids}
                reasons = {uid: None for uid in uids}
                with gen.stats() as st:
                    while responses := gen.next_generated():
                        for resp in responses:
                            if resp.finish_reason is not None:
                                reasons[resp.uid] = resp.finish_reason
                            if resp.finish_reason != "stop":
                                tok_lists[resp.uid].append(int(resp.token))
                if speed:
                    if st.prompt_time > 0 and st.prompt_tokens > 0:
                        prompt_tps_samples.append(float(st.prompt_tokens / st.prompt_time))
                    if st.generation_tps > 0:
                        gen_tps_samples.append(float(st.generation_tps))
            finally:
                gen.close()
            for (idx, _pt, _ids, _room), uid in zip(active, uids):
                seq = tok_lists[uid]
                token_seqs[idx] = seq
                texts[idx] = tokenizer.decode(seq)
                stopped[idx] = reasons[uid] == "stop"
            return (
                token_seqs,
                texts,
                stopped,
                (sum(prompt_tps_samples) / len(prompt_tps_samples)) if prompt_tps_samples else None,
                (sum(gen_tps_samples) / len(gen_tps_samples)) if gen_tps_samples else None,
            )

    stream_kwargs = {"kv_bits": int(kv_bits), "quantized_kv_start": 0} if kv_bits is not None else {}
    for idx, _prompt_text, ids, room in active:
        seq = []
        reason = None
        last_resp = None
        for resp in mlx_lm.stream_generate(
            model,
            tokenizer,
            prompt=ids,
            max_tokens=room,
            sampler=sampler,
            **stream_kwargs,
        ):
            last_resp = resp
            reason = resp.finish_reason
            if resp.finish_reason != "stop":
                seq.append(int(resp.token))
        token_seqs[idx] = seq
        texts[idx] = tokenizer.decode(seq)
        stopped[idx] = reason == "stop"
        if speed and last_resp is not None:
            if getattr(last_resp, "prompt_tps", 0.0) > 0:
                prompt_tps_samples.append(float(last_resp.prompt_tps))
            if getattr(last_resp, "generation_tps", 0.0) > 0:
                gen_tps_samples.append(float(last_resp.generation_tps))

    return (
        token_seqs,
        texts,
        stopped,
        (sum(prompt_tps_samples) / len(prompt_tps_samples)) if prompt_tps_samples else None,
        (sum(gen_tps_samples) / len(gen_tps_samples)) if gen_tps_samples else None,
    )


def _run_reference(spec, work_dir):
    model_path = spec["model"]
    texts = spec["texts"]
    prompts = spec["prompts"]
    max_tokens = int(spec["max_tokens_per_row"])
    rollout_tokens = int(spec["rollout_tokens"])
    kv_bits = spec.get("kv_bits")
    template_kwargs = spec.get("template_kwargs")

    model, tokenizer = mlx_lm.load(model_path)
    ctx = _context(model_path)
    eff_max = min(max_tokens, ctx) if ctx else max_tokens
    resolved_tkw = _resolve_template_kwargs(tokenizer, prompts, texts, template_kwargs)

    tokenized_rows = []
    for idx, text in enumerate(texts):
        ids = list(tokenizer.encode(str(text)))
        if eff_max and len(ids) > eff_max:
            ids = ids[:eff_max]
        if len(ids) < 2:
            continue
        tokenized_rows.append((idx, ids))

    _preflight_disk(
        work_dir,
        sum(len(ids) - 1 for _, ids in tokenized_rows),
        _vocab_size(model_path, tokenizer),
    )

    row_records = []
    ref_nll_sum = 0.0
    total_tokens = 0
    for idx, ids in tokenized_rows:
        inp = mx.array([ids[:-1]], dtype=mx.int32)
        targets = mx.array(ids[1:], dtype=mx.int32)
        logits = model(inp)[0].astype(mx.float32)
        finite = mx.all(mx.isfinite(logits))
        mx.eval(finite)
        if not bool(finite.item()):
            raise ActuatorRefusal(
                f"The MLX quantized comparison stopped: 16-bit reference produced non-finite "
                f"logits on evaluation row {idx}.",
                code="runtime_failed",
                facts={"runtime": "mlx", "stage": "reference", "row": idx},
            )
        # Compute reference NLL directly in float32 BEFORE rounding/saving shift-normalized
        # logits to float16 on disk.
        logp = nn.log_softmax(logits, axis=-1)
        picked = mx.take_along_axis(logp, targets[:, None], axis=-1).squeeze(-1)
        row_nll = float((-mx.sum(picked)).item())
        if not math.isfinite(row_nll):
            raise ActuatorRefusal(
                f"The MLX quantized comparison stopped: 16-bit reference produced non-finite NLL "
                f"on evaluation row {idx}.",
                code="runtime_failed",
                facts={"runtime": "mlx", "stage": "reference", "row": idx},
            )
        shifted = (logits - mx.max(logits, axis=-1, keepdims=True)).astype(mx.float16)
        mx.eval(shifted)
        npy_path = work_dir / f"ref_row_{idx:04d}.npy"
        mx.save(str(npy_path), shifted)
        n_tok = len(ids) - 1
        ref_nll_sum += row_nll
        total_tokens += n_tok
        row_records.append({"file": npy_path.name, "ids": ids})
        # Each row's logits (tokens x vocabulary, float32) differ in size from the last, so MLX's
        # buffer cache keeps every one unless it is released: 36 GB for 32 rows of a 0.6B model.
        del inp, targets, logits, finite, logp, picked, shifted
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    ref_seqs, ref_texts, ref_eos, _, _ = _rollout_mlx(
        model,
        tokenizer,
        prompts,
        rollout_tokens,
        kv_bits=None,
        use_batch=(kv_bits is None),
        context=ctx,
        speed=False,
        template_kwargs=resolved_tkw,
    )
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return {
        "dtype": _detect_dtype(model_path),
        "rows": row_records,
        "ref_nll_sum": ref_nll_sum,
        "total_tokens": total_tokens,
        "template_kwargs": resolved_tkw,
        "rollout_tokens": ref_seqs,
        "rollout_texts": ref_texts,
        "rollout_eos": ref_eos,
    }


def _run_quantized(spec, work_dir):
    model_path = spec["model"]
    ref_meta = json.loads((work_dir / "ref_meta.json").read_text(encoding="utf-8"))
    prompts = spec["prompts"]
    rollout_tokens = int(spec["rollout_tokens"])
    kv_bits = spec.get("kv_bits")
    speed = bool(spec.get("speed", True))
    resolved_tkw = ref_meta.get("template_kwargs", spec.get("template_kwargs"))

    model, tokenizer = mlx_lm.load(model_path)
    ctx = _context(model_path)

    kld_sum = 0.0
    q_nll_sum = 0.0
    top1_matches = 0
    total_tokens = 0
    prefill_tokens = 0
    prefill_seconds = 0.0

    for row_idx, record in enumerate(ref_meta["rows"]):
        ids = record["ids"]
        npy_path = work_dir / record["file"]
        inp = mx.array([ids[:-1]], dtype=mx.int32)
        targets = mx.array(ids[1:], dtype=mx.int32)
        t0 = time.perf_counter()
        q_logits = model(inp)[0].astype(mx.float32)
        mx.eval(q_logits)
        t1 = time.perf_counter()
        prefill_tokens += len(ids) - 1
        prefill_seconds += max(0.0, t1 - t0)

        ref_shifted = mx.load(str(npy_path)).astype(mx.float32)
        q_fin = mx.all(mx.isfinite(q_logits))
        r_fin = mx.all(mx.isfinite(ref_shifted))
        mx.eval(q_fin, r_fin)
        if not bool(q_fin.item()) or not bool(r_fin.item()):
            raise ActuatorRefusal(
                f"The MLX quantized comparison stopped: non-finite logits encountered on "
                f"evaluation row {row_idx}.",
                code="runtime_failed",
                facts={"runtime": "mlx", "stage": "quantized", "row": row_idx},
            )
        ref_logp = nn.log_softmax(ref_shifted, axis=-1)
        q_logp = nn.log_softmax(q_logits, axis=-1)
        p_ref = mx.exp(ref_logp)
        kld_tok = mx.sum(p_ref * (ref_logp - q_logp), axis=-1)
        q_picked = mx.take_along_axis(q_logp, targets[:, None], axis=-1).squeeze(-1)
        top_eq = mx.sum(mx.argmax(ref_logp, axis=-1) == mx.argmax(q_logp, axis=-1))
        kld_val = mx.sum(kld_tok)
        q_nll_val = -mx.sum(q_picked)
        mx.eval(kld_val, q_nll_val, top_eq)

        row_kld = float(kld_val.item())
        row_q_nll = float(q_nll_val.item())
        if not (math.isfinite(row_kld) and math.isfinite(row_q_nll)):
            raise ActuatorRefusal(
                f"The MLX quantized comparison stopped: non-finite KLD or NLL on evaluation "
                f"row {row_idx}.",
                code="runtime_failed",
                facts={"runtime": "mlx", "stage": "quantized", "row": row_idx},
            )
        kld_sum += row_kld
        q_nll_sum += row_q_nll
        top1_matches += int(top_eq.item())
        total_tokens += len(ids) - 1
        try:
            npy_path.unlink()
        except OSError:
            pass
        del inp, targets, q_logits, ref_shifted, q_fin, r_fin, ref_logp, q_logp, p_ref, kld_tok, q_picked, top_eq, kld_val, q_nll_val
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    q_seqs, q_texts, q_eos, prompt_tps, gen_tps = _rollout_mlx(
        model,
        tokenizer,
        prompts,
        rollout_tokens,
        kv_bits=kv_bits,
        use_batch=(kv_bits is None),
        context=ctx,
        speed=speed,
        template_kwargs=resolved_tkw,
    )
    if speed and prompt_tps is None and prefill_seconds > 0 and prefill_tokens > 0:
        prompt_tps = float(prefill_tokens / prefill_seconds)
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    if total_tokens <= 0:
        raise ActuatorRefusal(
            "The MLX quantized comparison scored zero tokens.",
            code="runtime_failed",
            facts={"runtime": "mlx", "stage": "quantized"},
        )
    # Use the exact float32 reference NLL computed before float16 logit caching.
    ref_nll_sum = float(ref_meta["ref_nll_sum"])
    raw_kld_mean = kld_sum / total_tokens
    mean_nll_ref = ref_nll_sum / total_tokens
    mean_nll_q = q_nll_sum / total_tokens
    top_agreement = top1_matches / total_tokens
    if not all(
        math.isfinite(v)
        for v in (raw_kld_mean, mean_nll_ref, mean_nll_q, top_agreement)
    ):
        raise ActuatorRefusal(
            "The MLX quantized comparison produced non-finite aggregate metrics.",
            code="runtime_failed",
            facts={"runtime": "mlx", "stage": "quantized"},
        )
    kld_mean = max(0.0, raw_kld_mean)
    ppl_ref = math.exp(min(mean_nll_ref, 80.0))
    ppl_q = math.exp(min(mean_nll_q, 80.0))
    delta_ppl = ppl_q - ppl_ref
    if not all(math.isfinite(v) for v in (kld_mean, ppl_ref, ppl_q, delta_ppl)):
        raise ActuatorRefusal(
            "The MLX quantized comparison produced non-finite perplexity metrics.",
            code="runtime_failed",
            facts={"runtime": "mlx", "stage": "quantized"},
        )
    return {
        "dtype": _detect_dtype(model_path),
        "kld_mean": kld_mean,
        "delta_ppl": delta_ppl,
        "ppl_ref": ppl_ref,
        "ppl_quant": ppl_q,
        "top_token_agreement": top_agreement,
        "tokens_scored": total_tokens,
        "rows_scored": len(ref_meta["rows"]),
        "reference_logit_cache_dtype": "float16",
        "template_kwargs": resolved_tkw,
        "rollout_tokens": q_seqs,
        "rollout_texts": q_texts,
        "rollout_eos": q_eos,
        "prompt_tokens_per_second": prompt_tps if speed else None,
        "generated_tokens_per_second": gen_tps if speed else None,
    }


def main():
    spec_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    work_dir = Path(sys.argv[3])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    # MLX keeps freed buffers for reuse up to its memory limit (45.6 GiB on a 48 GB Mac);
    # rows and replies of every length make each buffer a new size, so without a bound the
    # cache, not the model, fills the Mac. 1 GiB keeps reuse and leaves the rest.
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(1 << 30)
    if spec["stage"] == "reference":
        result = _run_reference(spec, work_dir)
    else:
        result = _run_quantized(spec, work_dir)
    out_path.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        from actuator.errors import ActuatorRefusal, plain_error, refusal_record

        if isinstance(exc, ActuatorRefusal):
            print(
                json.dumps({"refused": str(exc), "refusal": refusal_record(exc)}),
                file=sys.stderr,
            )
            sys.exit(2)
        sentence = plain_error(exc)
        if sentence is None:
            raise
        print(json.dumps({"refused": sentence, "refusal": refusal_record(exc)}), file=sys.stderr)
        sys.exit(2)
"""


def _run_quant_child(spec: Mapping[str, Any], work_dir: Path) -> dict[str, Any]:
    """Execute :data:`_QUANT_CHILD` in an isolated Python child process."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    stage = str(spec["stage"])
    spec_file = work_dir / f"{stage}_spec.json"
    out_file = work_dir / f"{stage}_out.json"
    spec_file.write_text(json.dumps(spec), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-c", _QUANT_CHILD, str(spec_file), str(out_file), str(work_dir)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    if done.returncode != 0:
        lines = done.stderr.strip().splitlines()
        try:
            payload = json.loads(lines[-1]) if lines else {}
            sentence = payload["refused"]
            record = payload.get("refusal") or {}
        except (ValueError, TypeError, KeyError, AttributeError):
            sentence, record = None, {}
        if sentence is not None:
            raise ActuatorRefusal(
                sentence,
                code=record.get("code"),
                facts=record.get("facts"),
                remedies=record.get("remedies", ()),
            )
        raise ActuatorDefect(
            f"mlx-lm quantized comparison ({stage}) exited {done.returncode}; stderr ends: "
            f"{done.stderr[-2000:]}"
        )
    return dict(json.loads(out_file.read_text(encoding="utf-8")))


def _preflight_mlx_logit_cache(
    work_dir: Path,
    model_path: str | Path,
    texts: Sequence[str],
    max_tokens_per_row: int,
) -> None:
    """Fast disk-space preflight before spawning the MLX reference child process."""
    vocab_size = 131072
    cfg_path = Path(model_path) / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
            vs = text_cfg.get("vocab_size") or cfg.get("vocab_size")
            if isinstance(vs, int) and vs > 0:
                vocab_size = vs
        except (OSError, ValueError):
            pass
    est_tokens = sum(min(int(max_tokens_per_row), max(1, len(t) // 4)) for t in texts)
    if est_tokens <= 0:
        return
    need_bytes = est_tokens * vocab_size * 2
    margin = max(need_bytes // 4, min(need_bytes, 64 << 20))
    required = need_bytes + margin
    try:
        free_bytes = shutil.disk_usage(work_dir).free
    except OSError:
        return
    if required > free_bytes:
        need_gib = required / (1 << 30)
        free_gib = free_bytes / (1 << 30)
        raise ActuatorRefusal(
            f"The MLX quantized comparison needs about {need_gib:.2f} GiB of temporary disk "
            f"space in {work_dir} to cache float16 reference logits (vocab {vocab_size:,}), "
            f"but only {free_gib:.2f} GiB is free. Free disk space or lower --context and try "
            f"again.",
            code="disk_full",
            facts={
                "dir": str(work_dir),
                "need_gib": round(need_gib, 2),
                "free_gib": round(free_gib, 2),
                "vocab_size": vocab_size,
            },
        )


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
) -> dict[str, Any]:
    """Compare a quantized MLX model against a 16-bit reference on the same texts and prompts.

    Runs the reference pass and the quantized pass in separate isolated child processes so
    reference and quantized weights never coexist in Apple Silicon unified memory. Reference
    NLL is computed directly in float32 before shift-normalized reference logits are cached to
    disk in float16 (``reference_logit_cache_dtype: "float16"``) for float32 KLD and
    ``top_token_agreement`` scoring, paired with greedy rollout divergence
    (``divergence_at_32``), EOS/repetition-loop ``sanity``, and measured throughput.
    """
    import importlib.util

    from actuator.errors import install_command
    from actuator.eval.quantized import (
        MAX_KLD_CONTEXT,
        compute_rollout_divergence,
        evaluate_rollout_sanity,
    )

    if importlib.util.find_spec("mlx") is None or importlib.util.find_spec("mlx_lm") is None:
        raise ActuatorRefusal(
            "The MLX quantized comparison needs mlx-lm on Apple Silicon: "
            f"{install_command('mlx')}",
            code="engine_missing",
            facts={"runtime": "mlx"},
            remedies=({"command": install_command("mlx")},),
        )

    if kv_bits is not None and (
        not isinstance(kv_bits, int) or isinstance(kv_bits, bool) or kv_bits not in (4, 8)
    ):
        raise ActuatorRefusal(
            f"MLX KV-cache quantization accepts 4 or 8 bits, not {kv_bits!r}.",
            code="compat_conflict",
            facts={"runtime": "mlx", "kv_bits": kv_bits},
        )
    if max_tokens_per_row < 2:
        raise ActuatorRefusal(
            f"max_tokens_per_row must be at least 2, got {max_tokens_per_row}."
        )
    if rollout_tokens < 1:
        raise ActuatorRefusal(f"rollout_tokens must be at least 1, got {rollout_tokens}.")
    text_list = [str(t) for t in texts if str(t).strip()]
    if not text_list:
        raise ActuatorRefusal("The MLX quantized comparison needs at least one non-empty text.")
    prompt_list: list[str | list[dict[str, Any]]] = []
    for p in prompts:
        if isinstance(p, str):
            if p.strip():
                prompt_list.append(p)
        elif isinstance(p, Sequence):
            turns = [dict(turn) for turn in p if isinstance(turn, Mapping)]
            if turns:
                prompt_list.append(turns)
    capped_tokens = min(int(max_tokens_per_row), MAX_KLD_CONTEXT)
    tkw = dict(template_kwargs) if template_kwargs is not None else None

    from actuator.actuators._mlx_compress import stage_mlx_compatible_source

    ref_resolved = _resolve_mlx_model(reference_path)
    quant_resolved = _resolve_mlx_model(quantized_path)
    ref_src = Path(ref_resolved)
    quant_src = Path(quant_resolved)

    with (
        stage_mlx_compatible_source(ref_src) as staged_ref,
        stage_mlx_compatible_source(quant_src) as staged_quant,
        tempfile.TemporaryDirectory(
            prefix="actuator-mlx-quant-", ignore_cleanup_errors=True
        ) as tmp,
    ):
        ref_for_mlx = str(staged_ref) if staged_ref != ref_src else ref_resolved
        quant_for_mlx = str(staged_quant) if staged_quant != quant_src else quant_resolved
        work = Path(tmp)
        _preflight_mlx_logit_cache(work, ref_for_mlx, text_list, capped_tokens)
        ref_out = _run_quant_child(
            {
                "stage": "reference",
                "model": ref_for_mlx,
                "texts": text_list,
                "prompts": prompt_list,
                "max_tokens_per_row": capped_tokens,
                "rollout_tokens": int(rollout_tokens),
                "kv_bits": kv_bits,
                "template_kwargs": tkw,
            },
            work,
        )
        if not ref_out.get("rows"):
            raise ActuatorRefusal(
                "The MLX quantized comparison found no text long enough to score (at least 2 tokens)."
            )
        (work / "ref_meta.json").write_text(
            json.dumps(ref_out, allow_nan=False), encoding="utf-8"
        )
        quant_out = _run_quant_child(
            {
                "stage": "quantized",
                "model": quant_for_mlx,
                "prompts": prompt_list,
                "rollout_tokens": int(rollout_tokens),
                "kv_bits": kv_bits,
                "speed": bool(speed),
                "template_kwargs": ref_out.get("template_kwargs", tkw),
            },
            work,
        )

    kld_mean = float(quant_out["kld_mean"])
    delta_ppl = float(quant_out["delta_ppl"])
    ppl_ref = float(quant_out["ppl_ref"])
    ppl_quant = float(quant_out["ppl_quant"])
    top_agreement = float(quant_out["top_token_agreement"])
    if not all(math.isfinite(v) for v in (kld_mean, delta_ppl, ppl_ref, ppl_quant, top_agreement)):
        raise ActuatorRefusal(
            "The MLX quantized comparison produced non-finite metrics.",
            code="runtime_failed",
            facts={"runtime": "mlx"},
        )

    divergence = compute_rollout_divergence(
        ref_out.get("rollout_tokens") or (),
        quant_out.get("rollout_tokens") or (),
        rollout_tokens=int(rollout_tokens),
    )
    sanity = evaluate_rollout_sanity(
        ref_out.get("rollout_texts") or (),
        quant_out.get("rollout_texts") or (),
        eos_ref=ref_out.get("rollout_eos"),
        eos_quant=quant_out.get("rollout_eos"),
        rollout_tokens=int(rollout_tokens),
    )
    return {
        "runtime": "mlx",
        "type": quant_out.get("dtype"),
        "kld_mean": kld_mean,
        "delta_ppl": delta_ppl,
        "ppl_ref": ppl_ref,
        "ppl_quant": ppl_quant,
        "top_token_agreement": top_agreement,
        "tokens_scored": int(quant_out["tokens_scored"]),
        "rows": int(quant_out["rows_scored"]),
        "max_tokens_per_row": capped_tokens,
        "kv_bits": kv_bits,
        "reference_logit_cache_dtype": "float16",
        "template_kwargs": quant_out.get("template_kwargs", ref_out.get("template_kwargs", tkw)),
        "divergence_at_32": divergence,
        "sanity": sanity,
        "prompt_tokens_per_second": quant_out.get("prompt_tokens_per_second"),
        "generated_tokens_per_second": quant_out.get("generated_tokens_per_second"),
    }


_SERVE_CHILD = """\
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.sample_utils import make_sampler


def _context(model_path):
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.is_file():
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = cfg.get("text_config") or cfg
    value = cfg.get("max_position_embeddings")
    return value if isinstance(value, int) and value > 0 else None


def _render_prompt(tokenizer, prompt, template_kwargs=None):
    if isinstance(prompt, str):
        return prompt, False
    if isinstance(prompt, list):
        if not prompt:
            return "", False
        if getattr(tokenizer, "chat_template", None) is not None and hasattr(
            tokenizer, "apply_chat_template"
        ):
            kwargs = dict(template_kwargs or {})
            try:
                return (
                    str(
                        tokenizer.apply_chat_template(
                            prompt,
                            tokenize=False,
                            add_generation_prompt=True,
                            **kwargs,
                        )
                    ),
                    True,
                )
            except TypeError:
                return (
                    str(
                        tokenizer.apply_chat_template(
                            prompt,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    ),
                    True,
                )
        return (
            "\\n".join(
                str(m.get("content", ""))
                for m in prompt
                if isinstance(m, dict) and str(m.get("content", "")).strip()
            ),
            False,
        )
    return str(prompt or ""), False


def _generate_one(model, tokenizer, prompt, max_tokens, *, kv_bits=None, context=None, template_kwargs=None):
    sampler = make_sampler(temp=0.0)
    bos = getattr(tokenizer, "bos_token", None)
    text, templated = _render_prompt(tokenizer, prompt, template_kwargs=template_kwargs)
    if not text:
        return {
            "text": "",
            "stopped": True,
            "prompt_tps": None,
            "gen_tps": None,
            "end_to_end_tok_s": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
    add_special = (not templated) and (bos is None or not text.startswith(bos))
    ids = tokenizer.encode(text, add_special_tokens=add_special)
    room = min(int(max_tokens), context - len(ids)) if context else int(max_tokens)
    if room <= 0:
        return {
            "text": "",
            "stopped": False,
            "prompt_tps": None,
            "gen_tps": None,
            "end_to_end_tok_s": None,
            "prompt_tokens": len(ids),
            "completion_tokens": 0,
        }
    stream_kwargs = {"kv_bits": int(kv_bits), "quantized_kv_start": 0} if kv_bits is not None else {}
    seq = []
    reason = None
    last_resp = None
    t0 = time.perf_counter()
    for resp in mlx_lm.stream_generate(
        model,
        tokenizer,
        prompt=ids,
        max_tokens=room,
        sampler=sampler,
        **stream_kwargs,
    ):
        last_resp = resp
        reason = resp.finish_reason
        if resp.finish_reason != "stop":
            seq.append(int(resp.token))
    elapsed = max(1e-6, time.perf_counter() - t0)
    decoded = tokenizer.decode(seq)
    prompt_tps = None
    gen_tps = None
    if last_resp is not None:
        raw_p = getattr(last_resp, "prompt_tps", 0.0)
        raw_g = getattr(last_resp, "generation_tps", 0.0)
        if raw_p and raw_p > 0:
            prompt_tps = float(raw_p)
        if raw_g and raw_g > 0:
            gen_tps = float(raw_g)
    total_toks = len(ids) + len(seq)
    end_to_end_tok_s = float(total_toks / elapsed) if total_toks > 0 else None
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return {
        "text": decoded,
        "stopped": reason == "stop",
        "prompt_tps": prompt_tps,
        "gen_tps": gen_tps,
        "end_to_end_tok_s": end_to_end_tok_s,
        "prompt_tokens": len(ids),
        "completion_tokens": len(seq),
    }


def main():
    spec_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(1 << 30)
    model_path = spec["model"]
    kv_bits = spec.get("kv_bits")
    template_kwargs = spec.get("template_kwargs")
    model, tokenizer = mlx_lm.load(model_path)
    ctx = _context(model_path)
    mode = spec["mode"]
    if mode == "prompts":
        max_tokens = int(spec["max_tokens"])
        items = [
            _generate_one(
                model,
                tokenizer,
                prompt,
                max_tokens,
                kv_bits=kv_bits,
                context=ctx,
                template_kwargs=template_kwargs,
            )
            for prompt in spec["prompts"]
        ]
        result = {"items": items}
    elif mode == "agent_pass":
        from actuator.eval.quantized_longctx import (
            _run_agent_pass_via_chat_fn,
        )
        from actuator.probes.envs import load_environment

        probes = list(spec["probes"])
        env_names = list(spec["env_names"])
        max_tasks = spec.get("max_tasks_per_env")
        loaded_envs = []
        for name in env_names:
            env = load_environment(name)
            tasks = list(env.tasks())
            if max_tasks is not None:
                tasks = tasks[: int(max_tasks)]
            loaded_envs.append((name, env, tasks))

        def _chat_fn(messages, max_tokens):
            out = _generate_one(
                model,
                tokenizer,
                list(messages),
                int(max_tokens),
                kv_bits=kv_bits,
                context=ctx,
                template_kwargs=template_kwargs,
            )
            return out["text"]

        probe_outcomes, env_results = _run_agent_pass_via_chat_fn(
            _chat_fn, probes=probes, loaded_envs=loaded_envs
        )
        result = {
            "probe_outcomes": probe_outcomes,
            "env_results": {
                name: {"passed": passed, "scores": scores}
                for name, (passed, scores) in env_results.items()
            },
        }
    else:
        raise ValueError(f"unknown MLX serve child mode {mode!r}")
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    out_path.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        from actuator.errors import ActuatorRefusal, plain_error, refusal_record

        if isinstance(exc, ActuatorRefusal):
            print(
                json.dumps({"refused": str(exc), "refusal": refusal_record(exc)}),
                file=sys.stderr,
            )
            sys.exit(2)
        sentence = plain_error(exc)
        if sentence is None:
            raise
        print(json.dumps({"refused": sentence, "refusal": refusal_record(exc)}), file=sys.stderr)
        sys.exit(2)
"""


def _validate_mlx_runtime_and_kv(kv_bits: int | None) -> int | None:
    import importlib.util

    from actuator.errors import install_command

    if importlib.util.find_spec("mlx") is None or importlib.util.find_spec("mlx_lm") is None:
        raise ActuatorRefusal(
            "MLX quantized evaluation needs mlx-lm on Apple Silicon: "
            f"{install_command('mlx')}",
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


def _run_serve_child(spec: Mapping[str, Any]) -> dict[str, Any]:
    from actuator.actuators._mlx_compress import stage_mlx_compatible_source

    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    raw_model = str(spec["model"])
    src_path = Path(raw_model)
    with (
        stage_mlx_compatible_source(src_path) as staged_model,
        tempfile.TemporaryDirectory(
            prefix="actuator-mlx-serve-", ignore_cleanup_errors=True
        ) as tmp,
    ):
        work = Path(tmp)
        spec_file = work / "spec.json"
        out_file = work / "out.json"
        run_spec = dict(spec)
        if staged_model != src_path:
            run_spec["model"] = str(staged_model)
        spec_file.write_text(json.dumps(run_spec), encoding="utf-8")
        done = subprocess.run(
            [sys.executable, "-c", _SERVE_CHILD, str(spec_file), str(out_file)],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        if done.returncode != 0:
            lines = done.stderr.strip().splitlines()
            try:
                payload = json.loads(lines[-1]) if lines else {}
                sentence = payload["refused"]
                record = payload.get("refusal") or {}
            except (ValueError, TypeError, KeyError, AttributeError):
                sentence, record = None, {}
            if sentence is not None:
                raise ActuatorRefusal(
                    sentence,
                    code=record.get("code"),
                    facts=record.get("facts"),
                    remedies=record.get("remedies", ()),
                )
            raise ActuatorDefect(
                f"mlx-lm generation child exited {done.returncode}; stderr ends: "
                f"{done.stderr[-2000:]}"
            )
        return dict(json.loads(out_file.read_text(encoding="utf-8")))


def run_mlx_prompts(
    model_path: str | Path,
    prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    *,
    max_tokens: int = 64,
    kv_bits: int | None = None,
    template_kwargs: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run greedy generation on ``prompts`` in an isolated MLX child process under the 1 GiB
    buffer-cache cap, applying ``kv_bits`` (4 or 8) when set."""
    norm_kv = _validate_mlx_runtime_and_kv(kv_bits)
    resolved = _resolve_mlx_model(model_path)
    prompt_list: list[Any] = [
        [dict(turn) for turn in p] if isinstance(p, Sequence) and not isinstance(p, str) else str(p)
        for p in prompts
    ]
    res = _run_serve_child(
        {
            "mode": "prompts",
            "model": resolved,
            "prompts": prompt_list,
            "max_tokens": int(max_tokens),
            "kv_bits": norm_kv,
            "template_kwargs": dict(template_kwargs) if template_kwargs is not None else None,
        }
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
    """Run one complete tool-call JSON + ``probes/envs`` pass inside one isolated MLX child
    process so Metal unified memory is freed cleanly between reference and quantized passes."""
    norm_kv = _validate_mlx_runtime_and_kv(kv_bits)
    resolved = _resolve_mlx_model(model_path)
    res = _run_serve_child(
        {
            "mode": "agent_pass",
            "model": resolved,
            "probes": [dict(p) for p in probes],
            "env_names": [str(n) for n in env_names],
            "max_tasks_per_env": max_tasks_per_env,
            "max_tokens": int(max_tokens),
            "kv_bits": norm_kv,
            "template_kwargs": dict(template_kwargs) if template_kwargs is not None else None,
        }
    )
    probe_outcomes = list(res.get("probe_outcomes") or ())
    raw_envs = res.get("env_results") or {}
    env_results: dict[str, tuple[list[bool], list[float]]] = {
        str(name): (
            [bool(v) for v in block.get("passed", ())],
            [float(s) for s in block.get("scores", ())],
        )
        for name, block in raw_envs.items()
    }
    return probe_outcomes, env_results
