"""GGUF files, judged with llama.cpp's own programs: llama-perplexity, llama-bench, llama-server."""

from __future__ import annotations

import json
import math
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from actuator.actuators._gguf_tools import find, locate_tools, program
from actuator.actuators.quantize import (
    _needs_no_mtp,
    _strip_zero_qwen35_output_biases,
    is_adapter,
    merged,
)
from actuator.compress import vocab_trim
from actuator.compress._gguf_io import kv_get, read_gguf_header
from actuator.errors import ActuatorRefusal
from actuator.eval import stats
from actuator.eval.heldout import row_text
from actuator.eval.quantized._request import (
    CONTEXT,
    EvalRequest,
    Workload,
    compare_rollouts,
    evaluation_rows,
    load_tokenizer,
    rollout_prompt,
    usable_prompts,
)
from actuator.eval.quantized._runner import SCHEMA, identity, write_document
from actuator.eval.quantized._sessions import (
    NOT_COMPARED,
    Ask,
    LlamaSession,
    Prompt,
    refuse,
    reply_speeds,
)
from actuator.eval.sanity import inspect_reply
from actuator.recipes.traits import inspect_model_traits
from actuator.runtime._process import query_gpu_mem_bytes_nvidia_smi
from actuator.runtime.llama_server import (
    build_llama_server_argv,
    plan_llama_server_offload,
    resolve_llama_server_bin,
)

_SHORT = re.compile(r"you need at least (\d+) tokens.*?tokenizes to only (\d+) tokens", re.DOTALL)
_HEADER = 12
_NAMED = re.compile(r"^model-(.+)\.gguf$")
_NUMBER = r"(-?[\d.]+)"
_ERROR = r"\s*-?[\d.]+\s*[^\w\s]\s*([\d.]+)"
STATISTICS = {
    "kld_mean": re.compile(rf"Mean\s+KLD:\s*{_NUMBER}"),
    "kld_stderr": re.compile(rf"Mean\s+KLD:{_ERROR}"),
    "kld_max": re.compile(rf"Maximum KLD:\s*{_NUMBER}"),
    "delta_ppl": re.compile(rf"Mean PPL\(Q\)-PPL\(base\)\s*:\s*{_NUMBER}"),
    "top_token_agreement": re.compile(rf"Same top p:\s*{_NUMBER}"),
    "top_token_agreement_stderr": re.compile(rf"Same top p:{_ERROR}\s*%"),
}
_REQUIRED = ("kld_mean", "delta_ppl", "top_token_agreement")
_PERCENT = ("top_token_agreement", "top_token_agreement_stderr")
_REDUCED = "reduced_vocabulary_only"
_LORA_PROMPTS = (
    "Explain in two concise sentences why version control matters for software teams.",
    "List three prime numbers greater than 20 and verify each is prime.",
    "Write a single Python function named add(a, b) that returns their sum.",
    "Summarize the difference between RAM and SSD storage in one short paragraph.",
)


def _tool(name: str, tools_dir: Path | None) -> Path:
    if tools_dir is not None and program(tools_dir, name).is_file():
        return program(tools_dir, name)
    return find(name, then=f" {NOT_COMPARED}.")


def _run_tool(command: list[str], log: Path | None, cwd: Path) -> tuple[str, str]:
    done = subprocess.run(
        command, capture_output=True, text=True, errors="replace", check=False, cwd=cwd
    )
    if log is not None:
        with log.open("a", encoding="utf-8") as kept:
            kept.write(f"$ {shlex.join(command)}\n{done.stdout}{done.stderr}")
    else:
        print(done.stdout + done.stderr, file=sys.stderr, flush=True)
    if done.returncode != 0:
        raise refuse(
            f"llama.cpp's {Path(command[0]).name} exited {done.returncode}; "
            f"{f'see {log}' if log else 'output above'}."
        )
    return done.stdout, done.stderr


def _bench_speed(bench: Path, file: Path, flags: Sequence[str], run: Callable) -> dict[str, Any]:
    speed: dict[str, Any] = {"prompt_tokens_per_second": None, "generated_tokens_per_second": None}
    for r in json.loads(run([str(bench), "-m", str(file), "-o", "json", *flags])[0] or "[]"):
        speed[f"{'generated' if r.get('n_gen') else 'prompt'}_tokens_per_second"] = float(
            r["avg_ts"]
        )
        backend = str(r.get("backends") or "").strip()
        if backend:
            dev = r.get("cpu_info" if backend.upper() == "CPU" else "gpu_info")
            speed.setdefault(
                "measured_on",
                {
                    "backends": backend,
                    "device": str(dev or "").strip() or None,
                    "threads": r.get("n_threads"),
                },
            )
        named = " ".join(str(r.get("model_type") or "").split(" ")[2:])
        if named:
            speed.setdefault("type", named)
    return speed


def _cpu_moe_layers(request: EvalRequest, file: Path, context: int) -> int | None:
    asked = request.cpu_moe
    if asked is None or (isinstance(asked, int) and not isinstance(asked, bool) and asked >= 0):
        return asked
    if not (isinstance(asked, str) and asked.strip().lower() == "auto"):
        raise refuse(f"cpu_moe must be 'auto' or a non-negative integer, got {asked!r}.")
    plans: list[Mapping[str, Any]] = []
    if len(request.files) == 1:
        plans.append(request.allocation or {})
        try:
            plans.append(
                json.loads((file.parent / "allocation-mask.json").read_text(encoding="utf-8"))
            )
        except (OSError, ValueError):
            pass
    for plan in plans:
        layers = plan.get("cpu_moe_layers")
        if (
            isinstance(layers, int)
            and (plan.get("context_length") or plan.get("context") or context) >= context
        ):
            return layers
    memory = query_gpu_mem_bytes_nvidia_smi()
    offload = plan_llama_server_offload(
        file, context=context, kv_quant=request.kv_quant, gpu_free_bytes=memory and memory[0]
    )
    layers = offload.get("cpu_moe")
    return int((offload.get("n_layers") if layers is True else layers) or 0)


def _vocab_coverage(
    untrimmed: Path, trimmed: Path, text: str, kept_ids: Sequence[int], tools_dir: Path | None
) -> dict[str, Any]:
    kept = set(kept_ids)
    vocab = vocab_trim.read_gguf_tokenizer(untrimmed)
    family = vocab_trim.tokenizer_family(vocab, untrimmed)
    try:
        before, after = (
            vocab_trim.count_tokens_llama_tokenize(f, [text], tools_dir=tools_dir)
            for f in (untrimmed, trimmed)
        )
    except ActuatorRefusal:
        return {
            "coverage_method": "unavailable",
            "tokenizer_family": family,
            "coverage_note": f"llama-tokenize is required for {vocab.model!r} ({family}).",
        }
    total = sum(before.values())
    if not total:
        return {}
    lost = {t: c for t, c in before.items() if t not in kept}
    dropped = sum(lost.values())
    after_total = sum(after.values())
    return {
        "unseen_tokens_before": total,
        "unseen_tokens_after": after_total,
        "unseen_dropped_tokens": dropped,
        "unseen_dropped_token_rate": round(dropped / total, 6),
        "unseen_token_coverage": round((total - dropped) / total, 6),
        "unseen_token_inflation": round(after_total / total, 6),
        "unseen_unique_tokens_before": len(before),
        "unseen_unique_tokens_dropped": len(lost),
        "coverage_method": "llama-tokenize",
        "tokenizer_family": family,
    }


def _reference_file(
    request: EvalRequest, work: Path, text: str, run: Callable
) -> tuple[Path, Path | None, str]:
    file = request.base
    before = request.untrimmed_base
    if file is None:
        model = request.reference
        script = Path("convert", "convert_hf_to_gguf.py")
        tools = (
            request.tools_dir
            if (request.tools_dir and (request.tools_dir / script).is_file())
            else locate_tools("convert")
        )
        converter = (tools / script).absolute()
        if not converter.is_file():
            raise refuse(f"llama.cpp's GGUF converter not found at {converter}.")
        if inspect_model_traits(model).gguf_drops_output:
            raise refuse(f"llama.cpp leaves out the separate output layer of {model}")
        if is_adapter(model):
            inside = request.run_dir and model.resolve().is_relative_to(request.run_dir.resolve())
            model = merged(request.run_dir if inside else None, model, work / "merged-ref")
        if request.verbose:
            print(f"  converting {model} to a 16-bit GGUF to judge against", flush=True)
        file = work / "16-bit.gguf"
        flags = ["--outtype", "auto", *(["--no-mtp"] if _needs_no_mtp(model) else [])]
        run([sys.executable, "-B", str(converter), str(model), "--outfile", str(file), *flags])
        _strip_zero_qwen35_output_biases(file)
        made = f"{converter.name} {' '.join(flags)} (deleted after judging)"
        before = None
    elif request.prune_experts is not None:
        made = f"{file.name}, unpruned 16-bit GGUF"
    elif request.reference is None:
        made = f"{file.name}, the 16-bit GGUF reference"
    else:
        made = f"{file.name}, the 16-bit GGUF actuator export converted"
    if request.vocab_trim is None:
        return file, before, made
    kept = request.kept_token_ids
    if (
        kept is not None
        and before is None
        and len(vocab_trim.read_gguf_tokenizer(file).tokens) > len(kept)
    ):
        before = file
        file = work / "16-bit-trimmed.gguf"
        samples = [
            line[i : i + 512] for line in text.splitlines() for i in range(0, len(line), 512)
        ][:64]
        vocab_trim.trim_gguf_vocab(
            before,
            file,
            kept,
            calibration_texts=samples
            or ["The quick brown fox jumps over the lazy dog. 0123456789"],
            tools_dir=request.tools_dir,
        )
    return file, before, f"{file.name}, vocabulary-trimmed 16-bit GGUF"


class SavedLogits:
    def __init__(
        self,
        program: Path,
        file: Path,
        text: Path,
        *flags: str,
        context: int,
        folder: Path,
        log: Path | None,
    ) -> None:
        self._program = str(program)
        self._run = partial(_run_tool, log=log, cwd=folder)
        self._kept = folder / "source.kld"
        self.said = self._ask(file, "-f", str(text.absolute()), "-c", str(context), *flags)
        self.needed: int | None = None
        self.tokens: int | None = None
        short = _SHORT.search(self.said)
        if short:
            self.needed, self.tokens = map(int, short.groups())
        elif not self._kept.is_file() or self._kept.stat().st_size <= _HEADER:
            self.needed = 2 * context

    def _ask(self, file: Path, *flags: str) -> str:
        return "\n".join(
            self._run(
                [
                    self._program,
                    "-m",
                    str(file.absolute()),
                    *flags,
                    "--kl-divergence-base",
                    str(self._kept),
                ]
            )
        )

    def compare(
        self, file: Path, *flags: str, patterns: Mapping[str, re.Pattern[str]] = STATISTICS
    ) -> dict[str, float | None]:
        said = self._ask(file, *flags, "--kl-divergence")
        values: dict[str, float | None] = {}
        for name, pattern in patterns.items():
            hit = pattern.search(said)
            val = float(hit[1]) if hit else None
            values[name] = val / 100.0 if val is not None and name in _PERCENT else val
        return values


def judge_gguf(request: EvalRequest) -> dict[str, Any]:
    scoring = request.run_kld
    perplexity = _tool("llama-perplexity", request.tools_dir) if scoring else None
    bench = _tool("llama-bench", request.tools_dir) if scoring and request.speed else None
    rows = evaluation_rows(request) if scoring else []
    text = "\n\n".join(map(row_text, rows)) + "\n"
    load = Workload(request, rows, load_tokenizer(request.reference))
    context = max(
        request.context,
        *request.long_context_lengths,
        4096 * request.agent_eval,
        (request.scored_context + request.rollout_tokens + 128) if load.prompts else 0,
    )
    server = (
        resolve_llama_server_bin(tools_dir=request.tools_dir, auto_install=False)
        if (load.prompts or request.long_context or request.agent_eval)
        else None
    )
    entries: list[dict[str, Any]] = []
    placed: list[int] = []
    with tempfile.TemporaryDirectory(
        prefix=".actuator-judge-", dir=request.out_dir, ignore_cleanup_errors=True
    ) as folder:
        work = Path(folder)
        tools = work / "tools"
        tools.mkdir()
        run = partial(_run_tool, log=request.log, cwd=tools)
        open_session = partial(LlamaSession, server, context=context, folder=tools, log=request.log)
        reference, before_trim, made = _reference_file(request, work, text, run)
        shrunk: dict[str, Any] = {}
        if request.vocab_trim is not None:
            cov = (
                _vocab_coverage(
                    before_trim, reference, text, request.kept_token_ids, request.tools_dir
                )
                if before_trim is not None and request.kept_token_ids is not None
                else {}
            )
            shrunk["vocab_trim"] = {**request.vocab_trim, "kld_scope": _REDUCED, **cov}
        if request.prune_experts is not None:
            scope = (
                f"{_REDUCED}_against_unpruned_16bit"
                if request.vocab_trim is not None
                else "combined_pruning_and_quantization_against_unpruned_16bit"
            )
            shrunk["prune_experts"] = {**request.prune_experts, "kld_scope": scope}
        artifact = identity(reference, "gguf")
        scored_ctx = request.scored_context
        if scoring:
            corpus = work / "unseen.txt"
            corpus.write_text(text, encoding="utf-8")
            source = SavedLogits(
                perplexity,
                reference,
                corpus,
                context=scored_ctx,
                folder=tools,
                log=request.log,
            )
            if source.needed and source.tokens and source.tokens >= 384 and scored_ctx > 128:
                fitted = max(128, ((source.tokens // 3) // 64) * 64)
                if fitted < scored_ctx:
                    if request.verbose:
                        print(
                            f"  fitting KLD window from {scored_ctx} to {fitted} tokens"
                            f" ({source.tokens:,} held-out tokens)",
                            flush=True,
                        )
                    scored_ctx = fitted
                    source = SavedLogits(
                        perplexity,
                        reference,
                        corpus,
                        context=scored_ctx,
                        folder=tools,
                        log=request.log,
                    )
            if source.needed:
                raise refuse(
                    f"needs at least {source.needed:,} tokens (got {source.tokens or 0:,}).",
                    tokens=source.tokens,
                    needed=source.needed,
                )
        if server is not None:
            with open_session(reference) as session:
                load.hide_needles(lambda said: len(session.tokenize(said)))
                expected = load.play(session)
        for file in request.files:
            cpu_moe = _cpu_moe_layers(request, file, context)
            flags = [
                *(
                    ["-ctk", request.kv_quant, "-ctv", request.kv_quant, "-fa", "on"]
                    if request.kv_quant
                    else []
                ),
                *(["-ncmoe", str(cpu_moe)] if cpu_moe else []),
            ]
            named = _NAMED.match(file.name)
            entry: dict[str, Any] = {
                "file": file.name,
                "artifact": identity(file, "gguf"),
                "type": named[1] if named else None,
            }
            if scoring:
                if request.verbose:
                    print(f"  judging {file.name} (llama-perplexity)", flush=True)
                values = source.compare(file, "-c", str(scored_ctx), *flags)
                if any(values[n] is None for n in _REQUIRED):
                    raise refuse(f"llama-perplexity printed no comparison for {file.name}.")
                if not all(math.isfinite(v) for v in values.values() if v is not None):
                    raise refuse(
                        f"llama-perplexity produced non-finite metrics for {file.name}.",
                        "runtime_failed",
                    )
                entry |= {**values, "rows": len(rows)}
                for blk in list(shrunk.values())[:1]:
                    entry["kld_scope"] = blk["kld_scope"]
            if bench is not None:
                speed = _bench_speed(bench, file, flags, run)
                kind = speed.pop("type", None)
                entry |= {**speed, "type": entry["type"] or kind}
            if cpu_moe is not None:
                entry["cpu_moe"] = cpu_moe
                placed.append(cpu_moe)
            if server is not None:
                served = {"kv_quant": request.kv_quant, "cpu_moe": cpu_moe}
                with open_session(file, **served) as session:
                    answered = load.play(session)
                if load.prompts:
                    entry |= compare_rollouts(
                        expected.rollouts, answered.rollouts, request.rollout_tokens
                    )
                argv = build_llama_server_argv(
                    server.name, file.name, port=0, context=context, **served
                )
                entry |= load.compare_served(expected, answered, serving_flags=argv, **served)
            entries.append(entry)
    names = (request.run_name, request.reference and request.reference.name)
    more = dict(shrunk)
    if scored_ctx != request.scored_context:
        more["context"] = scored_ctx
        more["eval_context"] = scored_ctx
        more["requested_context"] = request.context
        more["kld_context_fitted"] = True
    if load.prompts:
        chats = sum(not isinstance(p, str) for p in load.prompts)
        more["rollouts"] = {
            "prompts": len(load.prompts),
            "chat_template": chats,
            "text": len(load.prompts) - chats,
            "template_kwargs": load.template_kwargs,
        }
    return {
        "reference": {
            "model": "/".join(filter(None, names)) if names[1] else reference.name,
            "made": made,
            "artifact": artifact,
        },
        "rows": len(rows),
        "files": entries,
        "kv_quant": request.kv_quant,
        "cpu_moe": (placed[0] if len(set(placed)) == 1 else "auto") if placed else None,
        **more,
    }


def judge_lora_gguf(
    base_gguf: str | Path,
    lora_gguf: str | Path,
    *,
    prompts: Sequence[Prompt | Mapping[str, Any]] | None = None,
    output_dir: str | Path | None = None,
    max_tokens: int = 128,
    **options: Any,
) -> dict[str, Any]:
    base, lora = (Path(f).expanduser().absolute() for f in (base_gguf, lora_gguf))
    if not (base.is_file() and lora.is_file()):
        raise refuse(f"base or LoRA GGUF missing ({base}, {lora}).", "incompatible_block")
    header = read_gguf_header(lora)
    if kv_get(header, "general.type") != "adapter" or kv_get(header, "adapter.type") != "lora":
        raise refuse(f"{lora.name} is not a llama.cpp LoRA adapter GGUF.", "incompatible_block")
    out = None if output_dir is None else Path(output_dir).expanduser().absolute()
    request = EvalRequest.of(
        "gguf",
        [base],
        out or lora.parent,
        **{
            **options,
            "context": max(options.get("context") or CONTEXT, max_tokens + 256),
            "rollout_tokens": max_tokens,
        },
    )
    raw = (
        [rollout_prompt(p) if isinstance(p, Mapping) else p for p in prompts]
        if prompts is not None
        else (
            map(rollout_prompt, evaluation_rows(request))
            if request.data_file or request.run_dir
            else _LORA_PROMPTS
        )
    )
    asked = usable_prompts(raw, request.max_rollout_prompts)
    if not asked:
        raise refuse("no non-empty prompts provided.")
    server = resolve_llama_server_bin(tools_dir=request.tools_dir, auto_install=False)
    cpu_moe = _cpu_moe_layers(request, base, request.context)
    sides = []
    with tempfile.TemporaryDirectory(
        prefix=".actuator-lora-judge-", dir=out or lora.parent
    ) as folder:
        for adapter in (None, lora):
            with LlamaSession(
                server,
                base,
                context=request.context,
                folder=Path(folder),
                log=request.log,
                kv_quant=request.kv_quant,
                cpu_moe=cpu_moe,
                lora=adapter,
            ) as session:
                sides.append([session.complete(Ask(p, max_tokens)) for p in asked])
    before, after = sides
    compared = compare_rollouts(before, after, max_tokens)
    changed = [o.tokens != n.tokens for o, n in zip(before, after)]
    plain, adapted = (reply_speeds(s, weighted=True) for s in sides)
    written = (plain["generated_tokens_per_second"], adapted["generated_tokens_per_second"])
    judge_ends = max_tokens >= 128 or all(r.stopped for r in before)
    fine = [
        [
            not inspect_reply(r.text, eos_stopped=r.stopped if judge_ends else None)["failed"]
            for r in s
        ]
        for s in sides
    ]
    axis = stats.paired_axis(*fine)
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "runtime": "gguf-lora",
        "base_gguf": identity(base, "gguf"),
        "lora_gguf": identity(lora, "lora-gguf"),
        "lora_metadata": {
            "architecture": kv_get(header, "general.architecture"),
            "alpha": kv_get(header, "adapter.lora.alpha"),
            "tensor_count": header.tensor_count,
            "base_gguf_provenance": kv_get(header, "adapter.actuator.base_gguf"),
        },
        "context": request.context,
        "max_tokens": max_tokens,
        "n_prompts": len(asked),
        "rollout_comparison": compared["divergence_at_32"],
        "adapter_effect": {
            "n_prompts": len(asked),
            "changed_prompts": sum(changed),
            "change_rate": sum(changed) / len(asked),
        },
        "sanity": compared["sanity"],
        "paired_verdict": {
            "generation_health": {
                "n": len(before),
                "base_passed": axis.base_hits,
                "lora_passed": axis.trained_hits,
                "base_rate": axis.base_rate,
                "lora_rate": axis.trained_rate,
                "base_wilson_ci": list(stats.wilson_interval(axis.base_hits, len(before))),
                "lora_wilson_ci": list(stats.wilson_interval(axis.trained_hits, len(before))),
                "statistics": stats.paired_verdict_statistics(*fine),
            }
        },
        "speed": {
            "base": plain,
            "lora": adapted,
            "lora_vs_base_gen_ratio": written[1] / written[0] if all(written) else None,
        },
        "verdict": "passed" if compared["sanity"]["passed"] else "failed",
        "outputs": [
            {
                "prompt": p,
                "base_text": o.text,
                "lora_text": n.text,
                "base_eos": o.stopped,
                "lora_eos": n.stopped,
                "changed": d,
            }
            for p, o, n, d in zip(asked, before, after, changed)
        ],
        **({"kv_quant": request.kv_quant} if request.kv_quant is not None else {}),
        **({"cpu_moe": cpu_moe} if cpu_moe is not None else {}),
    }
    if out is not None:
        write_document(out, document)
    return document
