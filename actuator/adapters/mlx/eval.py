"""Scoring and generating with mlx-lm on a Mac: held-out rows, prompts, and quantized models.

The functions that take a model run this module as a child process, where :class:`_Model` holds
the loaded model.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from actuator.adapters.mlx import (
    MLX_WEIGHTS,
    common_prefix,
    encode_raw,
    is_commit,
    truncate_preference_pair,
)
from actuator.adapters.mlx._peft import (
    TOKENIZER_FILES,
    is_peft_adapter_dir,
    overlay_adapter_tokenizer,
    peft_to_mlx_adapter,
)
from actuator import engine
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import read_json
from actuator.modeling.probes import reads_thinking, render_chat
from actuator.runtime._process import answer_module, ask_module
from actuator.text.thinking import THINK_OPEN_MARKERS

__all__ = [
    "evaluate_heldout",
    "evaluate_pair",
    "judge_quantized_mlx",
    "plan_has_images",
]

_NO_THINKING = {"enable_thinking": False}


def plan_has_images(plan: Mapping[str, Any] | None) -> bool:
    """Whether a held-out plan shows the model pictures, which mlx-lm cannot read."""
    if not isinstance(plan, Mapping):
        return False
    if plan.get("content"):
        return True
    keys = ("messages", "prompt", "chosen", "rejected", "completion")
    img_types = ("image", "image_url", "input_image")
    for row in plan.get("rows") or ():
        if row.get("images") or row.get("image") not in (None, ""):
            return True
        turns = (t for k in keys for t in (row.get(k) if isinstance(row.get(k), list) else ()))
        for t in turns:
            if isinstance(t, Mapping) and isinstance(t.get("content"), list):
                for p in t["content"]:
                    if isinstance(p, Mapping) and (
                        str(p.get("type") or "").strip().lower() in img_types
                        or p.get("image") is not None
                        or p.get("image_url") is not None
                    ):
                        return True
    return False


def _refuse_images(plan: Mapping[str, Any]) -> None:
    if plan_has_images(plan):
        raise ActuatorRefusal(
            "Native MLX held-out evaluation scores text-only models and cannot encode images. "
            "Nothing was measured.",
            code="mlx_images_unsupported",
            facts={"engine": "mlx", "has_images": True},
        )


def _in_child(job: str, model: str, label: str, **spec: Any) -> dict[str, Any]:
    from actuator.actuators._mlx_compress import stage_mlx_compatible_source

    with stage_mlx_compatible_source(Path(model)) as staged:
        asked = {**spec, "job": job, "model": str(staged)}
        return ask_module(__name__, asked, doing=label, refusal="{why}")


def _resolve_mlx_model(model: str | Path, *, adapter_path: str | Path | None = None) -> str:
    """The model's local folder; an unpinned model takes the commit its adapter was trained on."""
    pinned = str(model)
    folder = Path(pinned).expanduser()
    if folder.exists():
        return str(folder)
    from actuator.adapters.trl.methods import pinned_snapshot
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(pinned)
    if adapter_path is not None and not is_commit(revision):
        config = read_json(Path(adapter_path) / "adapter_config.json") or {}
        base = str(config.get("base_model_name_or_path") or config.get("model") or "").strip()
        trained_on, commit = hub_source(base) if base else ("", None)
        commit = commit or str(config.get("revision") or "").strip()
        if trained_on == source and commit:
            pinned = f"{source}@{commit}"
    return str(pinned_snapshot(pinned, MLX_WEIGHTS))


def evaluate_heldout(
    model: str | Path, plan: Mapping[str, Any], *, adapter_path: str | Path | None = None
) -> dict[str, Any]:
    _refuse_images(plan)
    return _in_child(
        "heldout",
        _resolve_mlx_model(model, adapter_path=adapter_path),
        "mlx-lm native evaluation",
        plan=dict(plan),
        adapter=None if adapter_path is None else str(adapter_path),
    )["trained"]


def evaluate_pair(
    base_model: str | Path,
    plan: Mapping[str, Any],
    *,
    trained_model: str | Path | None = None,
    adapter_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The base and the trained model on the same rows; an adapter needs one model load for both."""
    _refuse_images(plan)
    if adapter_path is None:
        if trained_model is None:
            raise ValueError("pass either adapter_path or trained_model to evaluate_pair")
        return evaluate_heldout(base_model, plan), evaluate_heldout(trained_model, plan)
    scored = _in_child(
        "heldout",
        _resolve_mlx_model(base_model, adapter_path=adapter_path),
        "mlx-lm native evaluation",
        plan=dict(plan),
        adapter=str(adapter_path),
        baseline=True,
    )
    return scored["baseline"], scored["trained"]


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
    **passes: Any,
) -> dict[str, Any]:
    """Compare a quantized MLX model with its 16-bit reference, loading each of them once."""
    from actuator.eval.quantized import (
        MAX_KLD_CONTEXT,
        compute_rollout_divergence,
        evaluate_rollout_sanity,
    )

    asked = {"run_kld": True, "long_context_prompts": None, "agent_spec": None, **passes}
    if len(asked) > 3:
        raise TypeError(f"judge_quantized_mlx() got unexpected arguments: {sorted(passes)}")
    run_kld = bool(asked["run_kld"])
    if find_spec("mlx_lm") is None:
        raise engine.missing("MLX evaluation needs mlx-lm on Apple Silicon", "mlx", runtime="mlx")
    if kv_bits is not None and (isinstance(kv_bits, bool) or kv_bits not in (4, 8)):
        raise ActuatorRefusal(
            f"MLX KV-cache quantization accepts 4 or 8 bits, not {kv_bits!r}.",
            code="compat_conflict",
            facts={"runtime": "mlx", "kv_bits": kv_bits},
        )
    if (run_kld and max_tokens_per_row < 2) or rollout_tokens < 1:
        raise ActuatorRefusal(
            f"Invalid bounds: max_tokens_per_row={max_tokens_per_row}, "
            f"rollout_tokens={rollout_tokens}."
        )
    texts = [str(text) for text in texts if str(text).strip()]
    if run_kld and not texts:
        raise ActuatorRefusal("The MLX quantized comparison needs at least one non-empty text.")
    limit = min(int(max_tokens_per_row), MAX_KLD_CONTEXT)
    plain = [p if isinstance(p, str) else [dict(turn) for turn in p] for p in prompts]
    spec = {
        **asked,
        "run_kld": run_kld,
        "texts": texts,
        "max_tokens_per_row": limit,
        "prompts": [p for p in plain if (p.strip() if isinstance(p, str) else p)],
        "rollout_tokens": int(rollout_tokens),
        "kv_bits": kv_bits,
    }
    with tempfile.TemporaryDirectory(
        prefix="actuator-mlx-quant-", ignore_cleanup_errors=True
    ) as cache:

        def run_side(job: str, path: str | Path, label: str, **more: Any) -> dict[str, Any]:
            resolved = _resolve_mlx_model(path)
            return _in_child(job, resolved, f"mlx-lm quant {label}", **spec, cache=cache, **more)

        tpl = None if template_kwargs is None else dict(template_kwargs)
        reference = run_side("reference", reference_path, "reference", template_kwargs=tpl)
        if run_kld and not reference["rows"]:
            raise ActuatorRefusal("MLX quantized comparison found no text with >= 2 tokens.")
        quantized = run_side(
            "quantized",
            quantized_path,
            "candidate",
            template_kwargs=reference["template_kwargs"],
            rows=reference["rows"],
            reference_nll=reference["nll"],
        )
    out: dict[str, Any] = {
        "runtime": "mlx",
        "type": quantized["dtype"],
        "max_tokens_per_row": limit,
        "kv_bits": kv_bits,
        "reference_logit_cache_dtype": "float16",
        "template_kwargs": reference["template_kwargs"],
        "rows": len(reference["rows"]),
    }
    if run_kld:
        said = [
            [[r[k] for r in side["replies"]] for side in (reference, quantized)]
            for k in ("tokens", "text", "stopped")
        ]
        out.update(
            quantized["scores"],
            divergence_at_32=compute_rollout_divergence(*said[0], rollout_tokens=rollout_tokens),
            sanity=evaluate_rollout_sanity(
                *said[1], eos_ref=said[2][0], eos_quant=said[2][1], rollout_tokens=rollout_tokens
            ),
            prompt_tokens_per_second=quantized["prompt_tps"] if speed else None,
            generated_tokens_per_second=quantized["gen_tps"] if speed else None,
        )
    for key, src_key in (("long_context", "long_context_prompts"), ("agent", "agent_spec")):
        if asked[src_key] is not None:
            out[f"{key}_ref"] = reference[key]
            out[f"{key}_quant"] = quantized[key]
    return out


def _mean(values: Sequence[float | None]) -> float | None:
    known = [value for value in values if value]
    return sum(known) / len(known) if known else None


def _failed(why: str, stage: str, **facts: Any) -> ActuatorRefusal:
    return ActuatorRefusal(
        why, code="runtime_failed", facts={"runtime": "mlx", "stage": stage, **facts}
    )


def _context_limit(path: Path) -> int | None:
    cfg = read_json(path / "config.json") or {}
    cap = (cfg.get("text_config") or cfg).get("max_position_embeddings")
    return cap if isinstance(cap, int) and cap > 0 else None


class _Model:
    """A loaded MLX model and its tokenizer, in the child process."""

    def __init__(self, model: Any, tokenizer: Any, path: str, kv_bits: int | None = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.path = Path(path)
        self.kv_bits = kv_bits
        cfg = read_json(self.path / "config.json") or {}
        block = cfg.get("quantization")
        if not isinstance(block, dict):
            block = cfg.get("quantization_config")
        if not isinstance(block, dict) or "bits" not in block:
            self.dtype = str(cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16")
        else:
            mode = str(block.get("mode", "affine"))
            widths = {
                block["bits"],
                *(v["bits"] for v in block.values() if isinstance(v, dict) and "bits" in v),
            }
            self.dtype = mode + "/".join(map(str, sorted(widths))) if mode == "affine" else mode
        self.context = _context_limit(self.path)

    def chat(
        self,
        turns: list[Any],
        template: Mapping[str, Any] | None = None,
        *,
        tools: Any = None,
        reply: bool = True,
    ) -> list[int]:
        extra = dict(template or {})
        thinking = extra.pop("enable_thinking", None)
        return render_chat(
            self.tokenizer,
            turns,
            add_generation_prompt=reply,
            tokenize=True,
            thinking=thinking,
            tools=tools,
            template_kwargs=extra or None,
        )

    def prompt(
        self, prompt: str | list[Any], template: Mapping[str, Any] | None, tools: Any = None
    ) -> list[int]:
        if not prompt:
            return []
        if isinstance(prompt, list):
            return self.chat(prompt, template, tools=tools)
        return encode_raw(self.tokenizer, prompt)

    def generate(
        self, prompts: Sequence[list[int]], limit: int, *, together: bool = True
    ) -> list[dict[str, Any]]:
        """Greedy replies to tokenized prompts, eight at a time unless the KV cache is quantized."""
        import mlx.core as mx
        from mlx_lm.generate import batch_generate, stream_generate
        from mlx_lm.sample_utils import make_sampler

        greedy = make_sampler(temp=0.0)
        rooms = [min(limit, self.context - len(ids)) if self.context else limit for ids in prompts]
        for number, (ids, room) in enumerate(zip(prompts, rooms, strict=True)):
            if room <= 0:
                raise ActuatorRefusal(
                    f"MLX evaluation prompt {number} length ({len(ids):,}) exceeds model context "
                    f"({self.context:,}).",
                    code="runtime_failed",
                    facts={"runtime": "mlx", "prompt_tokens": len(ids), "context": self.context},
                )
        asked = [i for i, ids in enumerate(prompts) if ids]
        empty = dict.fromkeys(("prompt_tps", "gen_tps", "end_to_end_tok_s"))
        base = {"text": "", "stopped": True, "completion_tokens": 0, **empty}
        replies = [{**base, "tokens": [], "prompt_tokens": len(ids)} for ids in prompts]

        def record(i: int, tokens: list[int], stopped: bool, speeds: Any, seconds: float) -> None:
            replies[i].update(
                text=self.tokenizer.decode(tokens),
                tokens=tokens,
                stopped=stopped,
                prompt_tps=speeds.prompt_tps or None,
                gen_tps=speeds.generation_tps or None,
                end_to_end_tok_s=(len(prompts[i]) + len(tokens)) / max(1e-6, seconds),
                completion_tokens=len(tokens),
            )

        if together and self.kv_bits is None and len(asked) > 1:
            started = time.perf_counter()
            width = min(8, len(asked))
            batch = batch_generate(
                self.model,
                self.tokenizer,
                [prompts[i] for i in asked],
                max_tokens=[rooms[i] for i in asked],
                return_token_ids=True,
                sampler=greedy,
                completion_batch_size=width,
                prefill_batch_size=width,
            )
            seconds = time.perf_counter() - started
            for i, tokens in zip(asked, batch.token_ids or (), strict=True):
                record(i, list(tokens), len(tokens) < rooms[i], batch.stats, seconds)
            mx.clear_cache()
            return replies
        cache = {} if self.kv_bits is None else {"kv_bits": self.kv_bits, "quantized_kv_start": 0}
        for i in asked:
            started = time.perf_counter()
            tokens = []
            for said in stream_generate(
                self.model, self.tokenizer, prompts[i], max_tokens=rooms[i], sampler=greedy, **cache
            ):
                if said.finish_reason != "stop":
                    tokens.append(int(said.token))
            record(i, tokens, said.finish_reason == "stop", said, time.perf_counter() - started)
            mx.clear_cache()
        return replies

    def answered(self, prompt: Any, answer: Any, row: Mapping[str, Any]) -> tuple[list[int], int]:
        """The tokens of a prompt with its answer, and how many of them are the prompt's."""
        if isinstance(prompt, str) and isinstance(answer, str):
            end = self.tokenizer.eos_token or ""
            before = encode_raw(self.tokenizer, prompt) if prompt else []
            whole = encode_raw(self.tokenizer, prompt + answer.removesuffix(end) + end)
            return whole, common_prefix(before, whole)
        turns = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        if isinstance(answer, str):
            answer = [{"role": "assistant", "content": answer}]
        template = _template_of(row)
        tools = row.get("tools")
        whole = self.chat([*turns, *answer], template, tools=tools, reply=False)
        # Some templates open a reply with tokens the generation prompt lacks; two other answers
        # show how far the rendering is the same whatever is said.
        role = answer[0].get("role", "assistant") if answer else "assistant"
        others = [
            self.chat([*turns, {"role": role, "content": text}], template, tools=tools, reply=False)
            for text in ("A", "B")
        ]
        asked = self.chat(turns, template, tools=tools)
        fixed = min(common_prefix(whole, other) for other in others)
        return whole, max(common_prefix(asked, whole), fixed)

    def log_likelihood(self, ids: list[int], before: int) -> tuple[float, int]:
        """The answer's log-probability after its first ``before`` tokens, and its length."""
        import mlx.core as mx

        first = max(before, 1)
        if len(ids) <= first:
            return 0.0, 0
        logits = self.model(mx.array([ids[:-1]]))[0, first - 1 :].astype(mx.float32)
        return -_nll(logits, ids[first:]).item(), len(ids) - first

    def preference(self, row: Mapping[str, Any], limit: int) -> float | None:
        chosen, before = self.answered(row["prompt"], row["chosen"], row)
        rejected, other = self.answered(row["prompt"], row["rejected"], row)
        pair = truncate_preference_pair(chosen[: min(before, other)], chosen, rejected, limit)
        if pair is None or not pair[2]:
            return None
        return self.log_likelihood(pair[0], pair[2])[0] - self.log_likelihood(pair[1], pair[2])[0]

    def answer(self, prompt: Any, answer: Any, row: Mapping[str, Any], limit: int) -> Any:
        ids, before = self.answered(prompt, answer, row)
        cut = max(0, len(ids) - limit)
        return self.log_likelihood(ids[cut:], max(0, before - cut))

    def score(self, row: Mapping[str, Any], metric: str, limit: int) -> float | None:
        """One held-out row's value: NLL per token, or the reference pair's preference."""
        if metric != "nll":
            if "chosen" in row:
                return self.preference(row, limit)
            said, tokens = self.answer(row["prompt"], row["completion"], row, limit)
            return None if not tokens else said if row.get("label", True) else -said
        if isinstance(row.get("messages"), list):
            turns = row["messages"]
            pairs = [(turns[:i], [t]) for i, t in enumerate(turns) if t.get("role") == "assistant"]
        elif "completion" in row:
            pairs = [(row["prompt"], row["completion"])]
        else:
            pairs = [("", row["text"])] if "text" in row else []
        scored = [self.answer(prompt, answer, row, limit) for prompt, answer in pairs]
        tokens = sum(count for _, count in scored)
        return -sum(said for said, _ in scored) / tokens if tokens else None

    def replies(self, rows: Sequence[Mapping[str, Any]], limit: int) -> list[dict[str, Any]]:
        prompts = []
        for row in rows:
            asked = row.get("prompt", "")
            if isinstance(row.get("messages"), list):
                asked = list(row["messages"])
                while asked and asked[-1].get("role") == "assistant":
                    asked.pop()
            prompts.append(self.prompt(asked, _template_of(row), row.get("tools")))
        return self.generate(prompts, limit)

    def heldout(self, plan: Mapping[str, Any]) -> dict[str, Any]:
        """The plan's measurements, as ``actuator.eval.heldout`` reads them."""
        from actuator.eval.heldout import ANSWER_FLOOR

        rows = list(plan.get("rows") or ())
        metric = str(plan.get("metric", "nll"))
        shown = int(plan.get("examples") or 0)
        own = (read_json(self.path / "generation_config.json") or {}).get("max_new_tokens")
        room = int(plan.get("max_new_tokens") or max(own or 0, ANSWER_FLOOR))
        held: dict[str, Any] = {"metric": metric, "scorer": "mlx_native"}
        if metric == "reward":
            samples = int(plan.get("samples") or 1)
            replies = self.replies([row for row in rows for _ in range(samples)], room)
            texts = [reply["text"] for reply in replies]
            cids = [self.tokenizer.encode(t, add_special_tokens=False) for t in texts]
            held.update(samples=samples, completions=texts, completion_ids=cids)
            answers = replies[: shown * samples : samples]
        else:
            limit = int(plan.get("max_length") or 2048)
            held["values"] = [self.score(row, metric, limit) for row in rows]
            answers = self.replies(rows[:shown], room)
        held["answers"] = [reply["text"] for reply in answers]
        held["answers_eos"] = [reply["stopped"] for reply in answers]
        return {
            "heldout": held,
            "numerics": {"device": "mps", "engine": "mlx", "dtype": self.dtype},
        }

    def agent(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        """Tool-call probes and environment tasks, answered without thinking."""
        from actuator.eval.quantized._metrics import _run_agent_pass_via_chat_fn
        from actuator.probes.envs import load_environment

        environments = [(name, load_environment(name)) for name in spec["env_names"]]
        most = spec.get("max_tasks_per_env")
        probes, results = _run_agent_pass_via_chat_fn(
            lambda turns, limit: self.generate(
                [self.prompt(list(turns), _NO_THINKING)], int(limit)
            )[0]["text"],
            probes=spec["probes"],
            loaded_envs=[(name, env, list(env.tasks())[:most]) for name, env in environments],
        )
        return {"probe_outcomes": probes, "env_results": results}

    def logits(self, ids: list[int], stage: str, row: int) -> Any:
        import mlx.core as mx

        logits = self.model(mx.array([ids[:-1]]))[0].astype(mx.float32)
        if not mx.all(mx.isfinite(logits)).item():
            raise _failed(f"Non-finite logits on {stage} row {row}.", stage, row=row)
        return logits

    def reference(self, spec: Mapping[str, Any]) -> tuple[list[list[int]], float]:
        """Save each text's logits for :meth:`compare`; the texts' tokens and their NLL."""
        import mlx.core as mx

        from actuator.eval.quantized._sessions import _preflight_logit_cache_disk

        limit = min(spec["max_tokens_per_row"], self.context or spec["max_tokens_per_row"])
        rows = [ids[:limit] for ids in map(self.tokenizer.encode, spec["texts"]) if len(ids) > 1]
        nll = 0.0
        for number, ids in enumerate(rows):
            logits = self.logits(ids, "reference", number)
            nll += _nll(logits, ids[1:]).item()  # here, before the saved copy rounds them
            if not math.isfinite(nll):
                raise _failed(f"Non-finite NLL on reference row {number}.", "reference", row=number)
            if number == 0:
                _preflight_logit_cache_disk(
                    Path(spec["cache"]),
                    total_tokens=sum(len(ids) - 1 for ids in rows),
                    vocab_size=logits.shape[-1],
                )
            # float16 reaches 65504; relative to the top logit it keeps the likely tokens exact.
            shifted = (logits - mx.max(logits, axis=-1, keepdims=True)).astype(mx.float16)
            mx.save(str(Path(spec["cache"]) / f"{number}.npy"), shifted)
            mx.clear_cache()
        return rows, nll

    def compare(self, spec: Mapping[str, Any]) -> tuple[dict[str, float], float]:
        """This model's KL divergence and perplexity against the reference, and its speed."""
        import mlx.core as mx
        import mlx.nn as nn

        kld = nll = seconds = 0.0
        agreed = tokens = 0
        for number, ids in enumerate(spec["rows"]):
            started = time.perf_counter()
            logits = self.logits(ids, "quantized", number)
            seconds += time.perf_counter() - started
            saved = Path(spec["cache"]) / f"{number}.npy"
            reference = mx.load(str(saved)).astype(mx.float32)
            expected = nn.log_softmax(reference, axis=-1)
            measured = [
                mx.sum(mx.exp(expected) * (expected - nn.log_softmax(logits, axis=-1))),
                _nll(logits, ids[1:]),
                mx.sum(mx.argmax(reference, axis=-1) == mx.argmax(logits, axis=-1)),
            ]
            mx.eval(measured)
            divergence, own, same = (value.item() for value in measured)
            if not (math.isfinite(divergence) and math.isfinite(own)):
                raise _failed(
                    f"Non-finite KLD/NLL on quantized row {number}.", "quantized", row=number
                )
            kld += divergence
            nll += own
            agreed += same
            tokens += len(ids) - 1
            saved.unlink()
            mx.clear_cache()
        perplexity = math.exp(min(nll / tokens, 80.0))
        expected_perplexity = math.exp(min(spec["reference_nll"] / tokens, 80.0))
        scores = {
            "kld_mean": max(0.0, kld / tokens),
            "delta_ppl": perplexity - expected_perplexity,
            "ppl_ref": expected_perplexity,
            "ppl_quant": perplexity,
            "top_token_agreement": agreed / tokens,
            "tokens_scored": tokens,
        }
        return scores, tokens / seconds

    def quantization(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        """One side of :func:`judge_quantized_mlx`."""
        out: dict[str, Any] = {"dtype": self.dtype, "rows": [], "nll": 0.0, "replies": []}
        if spec["long_context_prompts"]:
            from actuator.eval.quantized._metrics import _NEEDLE_MAX_TOKENS

            asked = [self.prompt(prompt, _NO_THINKING) for prompt in spec["long_context_prompts"]]
            out["long_context"] = self.generate(asked, _NEEDLE_MAX_TOKENS, together=False)
        if spec["agent_spec"]:
            out["agent"] = self.agent(spec["agent_spec"])
        template = spec["template_kwargs"]
        prefill = None
        if spec["job"] == "reference":
            if template is None and self.thinks_unasked(spec):
                template = _NO_THINKING
            if spec["run_kld"]:
                out["rows"], out["nll"] = self.reference(spec)
        elif spec["run_kld"]:
            out["scores"], prefill = self.compare(spec)
        out["template_kwargs"] = template
        if spec["run_kld"]:
            prompts = [self.prompt(p, template) for p in spec["prompts"]]
            replies = self.generate(
                prompts, spec["rollout_tokens"], together=spec["kv_bits"] is None
            )
            out["replies"] = replies
            out["prompt_tps"] = _mean([r["prompt_tps"] for r in replies]) or prefill
            out["gen_tps"] = _mean([r["gen_tps"] for r in replies])
        return out

    def thinks_unasked(self, spec: Mapping[str, Any]) -> bool:
        """Whether the chat template can think although none of the examples do."""
        chats = [prompt for prompt in spec["prompts"] if isinstance(prompt, list)]
        said = [*spec["texts"], *(str(turn.get("content")) for chat in chats for turn in chat)]
        return (
            bool(chats)
            and reads_thinking(self.tokenizer)
            and not any(marker in text for text in said for marker in THINK_OPEN_MARKERS)
        )


def _nll(logits: Any, targets: list[int]) -> Any:
    import mlx.core as mx
    import mlx.nn as nn

    return nn.losses.cross_entropy(logits, mx.array(targets), reduction="sum")


def _template_of(row: Mapping[str, Any]) -> dict[str, Any] | None:
    from actuator.data.rows import clean_chat_template_kwargs

    return clean_chat_template_kwargs(row.get("chat_template_kwargs")) or None


def _apply_mlx_adapter(model: Any, tokenizer: Any, base_path: Path, adapter_path: Path) -> Any:
    """Attach a PEFT or MLX adapter onto ``model`` in-place and return its overlaid tokenizer."""
    from mlx_lm.tuner.utils import load_adapters

    with tempfile.TemporaryDirectory(prefix="actuator-mlx-peft-") as scratch:
        tmp = Path(scratch)
        weights = (
            peft_to_mlx_adapter(adapter_path, tmp / "adapter")
            if is_peft_adapter_dir(adapter_path)
            else adapter_path
        )
        load_adapters(model, str(weights))
        model.eval()
        if not any((adapter_path / name).is_file() for name in TOKENIZER_FILES):
            return tokenizer
        from mlx_lm.utils import load_tokenizer

        folder = tmp / "tokenizer"
        folder.mkdir()
        shutil.copyfile(base_path / "config.json", folder / "config.json")
        overlay_adapter_tokenizer(base_path, folder)
        overlay_adapter_tokenizer(adapter_path, folder)
        stops = (read_json(base_path / "config.json") or {}).get("eos_token_id")
        return load_tokenizer(folder, eos_token_ids=stops)


def load_mlx_with_adapter(
    base_path: Path, adapter_path: Path | None
) -> tuple[Any, Any, Any, int | None]:
    """Load an MLX base model with an optional PEFT or MLX adapter."""
    import mlx_lm

    model, base_tok = mlx_lm.load(str(base_path))
    trained_tok = (
        base_tok
        if adapter_path is None
        else _apply_mlx_adapter(model, base_tok, base_path, adapter_path)
    )
    return model, base_tok, trained_tok, _context_limit(base_path)


def _heldout(spec: Mapping[str, Any]) -> dict[str, Any]:
    import mlx_lm

    path = spec["model"]
    plan = spec["plan"]
    model, tokenizer = mlx_lm.load(path)
    scored = {}
    if spec.get("baseline"):
        scored["baseline"] = _Model(model, tokenizer, path).heldout(plan)
    if spec["adapter"] is not None:
        tokenizer = _apply_mlx_adapter(model, tokenizer, Path(path), Path(spec["adapter"]))
    scored["trained"] = _Model(model, tokenizer, path).heldout(plan)
    return scored


def answer(spec: dict[str, Any]) -> dict[str, Any]:
    import mlx.core as mx
    import mlx_lm

    if spec["job"] == "heldout":
        return _heldout(spec)
    mx.set_cache_limit(1 << 30)
    kv_bits = None if spec["job"] == "reference" else spec["kv_bits"]
    model = _Model(*mlx_lm.load(spec["model"]), spec["model"], kv_bits)
    return model.quantization(spec)


if __name__ == "__main__":
    answer_module(answer)
