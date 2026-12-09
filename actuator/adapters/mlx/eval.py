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
import os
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
    "render_row_pairs",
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
    tools = row.get("tools")
    tkw = row.get("chat_template_kwargs")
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
    tools = row.get("tools")
    tkw = row.get("chat_template_kwargs")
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
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    with tempfile.TemporaryDirectory(prefix="actuator-mlx-eval-") as tmp:
        work = Path(tmp)
        spec_file = work / "spec.json"
        out_file = work / "out.json"
        spec_file.write_text(json.dumps(spec), encoding="utf-8")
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
