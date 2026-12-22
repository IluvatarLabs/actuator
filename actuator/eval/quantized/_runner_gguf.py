"""GGUF tool execution, reference conversion, KLD scoring, CPU-MoE resolution, and LoRA-GGUF judging."""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.actuators.quantize import (
    _needs_no_mtp,
    _strip_zero_qwen35_output_biases,
    refuse_dropped_output,
)
from actuator.errors import ActuatorRefusal
from actuator.eval.quantized import _metrics as _m
from actuator.probes.envs import load_environment
from actuator.runtime.llama_server import resolve_llama_server_bin, run_llama_server_rollouts

_SHORT = re.compile(r"you need at least (\d+) tokens.*?tokenizes to only (\d+) tokens", re.DOTALL)
_HEADER = 12
_NAMED = re.compile(r"^model-(.+)\.gguf$")
_STATISTICS = {
    "kld_mean": re.compile(r"Mean\s+KLD:\s*(-?[\d.]+)"),
    "kld_stderr": re.compile(r"Mean\s+KLD:\s*-?[\d.]+\s*[^\w\s]\s*([\d.]+)"),
    "kld_max": re.compile(r"Maximum KLD:\s*(-?[\d.]+)"),
    "delta_ppl": re.compile(r"Mean PPL\(Q\)-PPL\(base\)\s*:\s*(-?[\d.]+)"),
    "top_token_agreement": re.compile(r"Same top p:\s*(-?[\d.]+)"),
    "top_token_agreement_stderr": re.compile(r"Same top p:\s*-?[\d.]+\s*[^\w\s]\s*([\d.]+)\s*%"),
}
_REQUIRED = ("kld_mean", "delta_ppl", "top_token_agreement")
_DEFAULT_LORA_GGUF_PROMPTS: tuple[str, ...] = (
    "Explain in two concise sentences why version control matters for software teams.",
    "List three prime numbers greater than 20 and verify each is prime.",
    "Write a single Python function named add(a, b) that returns their sum.",
    "Summarize the difference between RAM and SSD storage in one short paragraph.",
)
_JUDGE_EXPORT_OPTS = frozenset(
    {
        "base",
        "speed",
        "verbose",
        "tools_dir",
        "log",
        "data_file",
        "calibration_file",
        "kv_quant",
        "context",
        "cpu_moe",
        "rollout_prompts",
        "rollout_tokens",
        "max_rollout_prompts",
        "rollout_check",
        "allocation",
        "reference_model",
        "out_dir",
        "base_given",
        "vocab_trim",
        "untrimmed_base",
        "kept_token_ids",
        "prune_experts",
        "run_kld",
        "long_context",
        "long_context_lengths",
        "needles_per_length",
        "agent_eval",
        "agent_envs",
        "max_agent_tasks",
    }
)
_LORA_GGUF_OPTS = frozenset(
    {
        "prompts",
        "max_tokens",
        "output_dir",
        "data_file",
        "run_dir",
        "calibration_file",
        "max_prompts",
        "context",
        "kv_quant",
        "cpu_moe",
        "tools_dir",
        "log",
        "verbose",
        "template_kwargs",
        "startup_timeout",
        "scorer",
    }
)


def _tool(name: str, *, tools_dir: Path | None = None) -> Path:
    from actuator.actuators._gguf_tools import LLAMA_CPP, locate_tools

    exe = f"{name}.exe" if os.name == "nt" and not name.endswith(".exe") else name
    if tools_dir is not None:
        cand = tools_dir / "bin" / exe
        if cand.is_file():
            return cand
    path = (locate_tools(need_perplexity=True) / "bin" / exe).absolute()
    if not path.is_file():
        from actuator import engine

        raise ActuatorRefusal(
            (
                f"{_m._NOT_COMPARED}: llama.cpp's {name} is not installed (looked for {path}; "
                f"release {LLAMA_CPP})."
            ),
            code="export_tools_missing",
            facts={"tool": "llama.cpp", "path": str(path), "published": engine.tools_published()},
            remedies=({"addon": engine.ADDON},) if engine.tools_missing() else (),
        )
    return path


def _run_tool(command: list[str], log: Path | None, cwd: Path) -> tuple[str, str]:
    done = subprocess.run(
        command, capture_output=True, text=True, errors="replace", check=False, cwd=cwd
    )
    if log is not None:
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"$ {shlex.join(command)}\n{done.stdout}{done.stderr}")
    else:
        print(done.stdout + done.stderr, file=sys.stderr, flush=True)
    if done.returncode != 0:
        raise ActuatorRefusal(
            (
                f"{_m._NOT_COMPARED}: llama.cpp's {Path(command[0]).name} exited "
                f"{done.returncode}; {'see ' + str(log) if log else 'output above'}."
            )
        )
    return done.stdout, done.stderr


def _gguf_flags(kv_quant: str | None, cpu_moe: int | None) -> list[str]:
    return [
        *((["-ctk", kv_quant, "-ctv", kv_quant, "-fa", "on"]) if kv_quant else ()),
        *((["-ncmoe", str(cpu_moe)]) if (cpu_moe and cpu_moe > 0) else ()),
    ]


def _bench_speed(
    bench: Path,
    file: Path,
    log: Path | None,
    cwd: Path,
    *,
    kv_quant: str | None,
    cpu_moe: int | None,
) -> dict[str, Any]:
    results = json.loads(
        _run_tool(
            [str(bench), "-m", str(file), "-o", "json", *_gguf_flags(kv_quant, cpu_moe)], log, cwd
        )[0]
        or "[]"
    )
    speed: dict[str, Any] = {
        "prompt_tokens_per_second": None,
        "generated_tokens_per_second": None,
        "measured_on": None,
        "type": None,
    }
    for r in results:
        speed["generated_tokens_per_second" if r.get("n_gen") else "prompt_tokens_per_second"] = (
            float(r["avg_ts"])
        )
        b = str(r.get("backends") or "").strip()
        if b and speed["measured_on"] is None:
            speed["measured_on"] = {
                "backends": b,
                "device": str(r.get("gpu_info" if b.upper() != "CPU" else "cpu_info") or "").strip()
                or None,
                "threads": r.get("n_threads"),
            }
        named = str(r.get("model_type") or "").split(" ")[2:]
        if named and speed["type"] is None:
            speed["type"] = " ".join(named)
    return speed


def _load_agent_workload(
    env_names: Sequence[str], max_tasks_per_env: int | None
) -> tuple[list[dict[str, Any]], list[tuple[str, Any, list[Any]]]]:
    if max_tasks_per_env is not None and (
        not isinstance(max_tasks_per_env, int)
        or isinstance(max_tasks_per_env, bool)
        or max_tasks_per_env < 1
    ):
        raise ActuatorRefusal(
            f"max_tasks_per_env must be a positive integer, got {max_tasks_per_env!r}."
        )
    loaded = [
        (
            n,
            env := load_environment(n),
            list(env.tasks())[:max_tasks_per_env]
            if max_tasks_per_env is not None
            else list(env.tasks()),
        )
        for n in env_names
    ]
    probes = (
        list(_m.TOOL_CALL_JSON_PROBES)[:max_tasks_per_env]
        if max_tasks_per_env is not None
        else list(_m.TOOL_CALL_JSON_PROBES)
    )
    return probes, loaded


def _run_needles_on_chat(
    cases: Sequence[_m.NeedleCase],
    chat_fn: Callable[[Sequence[Mapping[str, Any]], int], dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "passed": _m.grade_passkey_reply(r["text"], c.passkey),
            "prompt_tok_s": r.get("prompt_tok_s"),
            "gen_tok_s": r.get("gen_tok_s"),
            "end_to_end_tok_s": r.get("end_to_end_tok_s"),
            "prompt_tokens": r.get("prompt_tokens"),
        }
        for c in cases
        for r in (chat_fn(c.messages, _m._NEEDLE_MAX_TOKENS),)
    ]


def _prepare_gguf_reference(
    base: Path | None,
    model: Path | None,
    run_path: Path | None,
    work: Path,
    started: Path,
    *,
    ctx: Mapping[str, Any],
) -> tuple[Path, Path | None, str]:
    from actuator.actuators._gguf_tools import locate_tools

    tools_dir = ctx.get("tools_dir")
    log = ctx.get("log")
    verbose = bool(ctx.get("verbose", True))
    vocab_trim = ctx.get("vocab_trim")
    untrimmed_base = ctx.get("untrimmed_base")
    kept_token_ids = ctx.get("kept_token_ids")
    ref_cal_texts = ctx.get("ref_cal_texts") or ()
    prune_experts = ctx.get("prune_experts")
    base_given = bool(ctx.get("base_given", False))

    if base is None:
        assert model is not None
        conv_root = (
            tools_dir
            if (
                tools_dir is not None
                and (tools_dir / "convert" / "convert_hf_to_gguf.py").is_file()
            )
            else locate_tools(need_converter=True)
        )
        converter = (conv_root / "convert" / "convert_hf_to_gguf.py").absolute()
        if not converter.is_file():
            raise ActuatorRefusal(
                f"{_m._NOT_COMPARED}: llama.cpp's GGUF converter not found at {converter}."
            )
        refuse_dropped_output(model, f"{_m._NOT_COMPARED}.")
        from actuator.actuators import quantize as _q

        src = (
            _q.merged(
                run_path
                if (run_path and model.resolve().is_relative_to(run_path.resolve()))
                else None,
                model,
                work / "merged-ref",
            )
            if _q.is_adapter(model)
            else model
        )
        base = work / "16-bit.gguf"
        no_mtp = _needs_no_mtp(src)
        if verbose:
            print(f"  converting {src} to a 16-bit GGUF to judge against", flush=True)
        _run_tool(
            [
                sys.executable,
                "-B",
                str(converter),
                str(src),
                "--outfile",
                str(base),
                "--outtype",
                "auto",
                *(["--no-mtp"] if no_mtp else []),
            ],
            log,
            started,
        )
        _strip_zero_qwen35_output_biases(base)
        made = (
            f"{converter.name} --outtype auto{' --no-mtp' if no_mtp else ''} (deleted after "
            "judging)"
        )
        if vocab_trim is not None and kept_token_ids is not None:
            from actuator.compress import vocab_trim as vt

            untrimmed_base = base
            trimmed = work / "16-bit-trimmed.gguf"
            vt.trim_gguf_vocab(
                untrimmed_base,
                trimmed,
                kept_token_ids,
                calibration_texts=ref_cal_texts,
                tools_dir=tools_dir,
            )
            base = trimmed
            made = f"{trimmed.name}, vocabulary-trimmed 16-bit GGUF"
        return base, untrimmed_base, made
    if vocab_trim is not None and kept_token_ids is not None and untrimmed_base is None:
        from actuator.compress import vocab_trim as vt

        if len(vt.read_gguf_tokenizer(base).tokens) > len(kept_token_ids):
            untrimmed_base = base
            trimmed = work / "16-bit-trimmed.gguf"
            vt.trim_gguf_vocab(
                untrimmed_base,
                trimmed,
                kept_token_ids,
                calibration_texts=ref_cal_texts,
                tools_dir=tools_dir,
            )
            base = trimmed
    made = (
        f"{base.name}, vocabulary-trimmed 16-bit GGUF"
        if vocab_trim is not None
        else (
            f"{base.name}, unpruned 16-bit GGUF"
            if prune_experts is not None
            else (
                f"{base.name}, the 16-bit GGUF reference"
                if base_given
                else f"{base.name}, the 16-bit GGUF actuator export converted"
            )
        )
    )
    return base, untrimmed_base, made


def _score_gguf_kld_file(
    path: Path, *, perplexity: Path, bench: Path | None, logits: Path, ctx: Mapping[str, Any]
) -> dict[str, Any]:
    eval_context = int(ctx["eval_context"])
    kv_str = ctx.get("kv_str")
    cpu_moe = ctx.get("cpu_moe")
    rows = int(ctx["rows"])
    log = ctx.get("log")
    cwd = ctx["cwd"]
    verbose = bool(ctx.get("verbose", True))
    vocab_trim_doc = ctx.get("vocab_trim_doc")
    prune_experts_doc = ctx.get("prune_experts_doc")
    if verbose:
        print(f"  judging {path.name} (llama-perplexity)", flush=True)
    out = "\n".join(
        _run_tool(
            [
                str(perplexity),
                "-m",
                str(path),
                "-c",
                str(eval_context),
                "--kl-divergence-base",
                str(logits),
                "--kl-divergence",
                *_gguf_flags(kv_str, cpu_moe),
            ],
            log,
            cwd,
        )
    )
    found = {k: p.search(out) for k, p in _STATISTICS.items()}
    if not all(found[k] for k in _REQUIRED):
        raise ActuatorRefusal(
            f"{_m._NOT_COMPARED}: llama-perplexity printed no comparison for {path.name}."
        )
    kld_m = float(found["kld_mean"].group(1))
    dppl = float(found["delta_ppl"].group(1))
    top_a = float(found["top_token_agreement"].group(1)) / 100.0
    kld_se = float(found["kld_stderr"].group(1)) if found["kld_stderr"] else None
    kld_mx = float(found["kld_max"].group(1)) if found["kld_max"] else None
    top_se = (
        float(found["top_token_agreement_stderr"].group(1)) / 100.0
        if found["top_token_agreement_stderr"]
        else None
    )
    if not all(
        math.isfinite(v)
        for v in (kld_m, dppl, top_a, *(x for x in (kld_se, kld_mx, top_se) if x is not None))
    ):
        raise ActuatorRefusal(
            f"{_m._NOT_COMPARED}: llama-perplexity produced non-finite metrics for {path.name}.",
            code="runtime_failed",
        )
    named = _NAMED.match(path.name)
    entry: dict[str, Any] = {
        "file": path.name,
        "artifact": _m._identity(path, format_name="gguf"),
        "type": named.group(1) if named else None,
        "kld_mean": kld_m,
        "kld_stderr": kld_se,
        "kld_max": kld_mx,
        "delta_ppl": dppl,
        "top_token_agreement": top_a,
        "top_token_agreement_stderr": top_se,
        "rows": rows,
    }
    if vocab_trim_doc is not None:
        entry["kld_scope"] = "reduced_vocabulary_only"
    elif prune_experts_doc is not None:
        entry["kld_scope"] = "combined_pruning_and_quantization_against_unpruned_16bit"
    if bench is not None:
        sp = _bench_speed(bench, path, log, cwd, kv_quant=kv_str, cpu_moe=cpu_moe)
        entry.update(
            {
                "prompt_tokens_per_second": sp["prompt_tokens_per_second"],
                "generated_tokens_per_second": sp["generated_tokens_per_second"],
            }
        )
        if sp["measured_on"] is not None:
            entry["measured_on"] = sp["measured_on"]
        if entry["type"] is None and sp["type"]:
            entry["type"] = sp["type"]
    return entry


def _validate_gguf_cpu_moe(raw: Any) -> int | str | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or (isinstance(raw, int) and raw < 0):
        raise ActuatorRefusal(
            f"{_m._NOT_COMPARED}: cpu_moe must be 'auto' or a non-negative integer, got {raw!r}."
        )
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and raw.strip().lower() == "auto":
        return "auto"
    raise ActuatorRefusal(
        f"{_m._NOT_COMPARED}: cpu_moe must be 'auto' or a non-negative integer, got {raw!r}."
    )


def _resolve_gguf_cpu_moe(
    raw: Any,
    gguf_file: Path,
    *,
    context: int,
    kv_quant: str | None,
    allocation: Mapping[str, Any] | None,
    allow_mask_file: bool = True,
) -> int | None:
    norm = _validate_gguf_cpu_moe(raw)
    if norm != "auto":
        return norm
    sources: list[Mapping[str, Any]] = [allocation] if isinstance(allocation, Mapping) else []
    if allow_mask_file:
        mf = gguf_file.parent / "allocation-mask.json"
        if mf.is_file():
            try:
                doc = json.loads(mf.read_text(encoding="utf-8"))
                if isinstance(doc, Mapping):
                    sources.append(doc)
            except (OSError, ValueError):
                pass
    for src in sources:
        al = src.get("cpu_moe_layers")
        sc = src.get("context_length", src.get("context"))
        if (
            isinstance(al, int)
            and not isinstance(al, bool)
            and al >= 0
            and (not isinstance(sc, int) or isinstance(sc, bool) or sc >= context)
        ):
            return al
    from actuator.runtime._process import query_gpu_mem_bytes_nvidia_smi
    from actuator.runtime.llama_server import plan_llama_server_offload

    mem = query_gpu_mem_bytes_nvidia_smi()
    plan = plan_llama_server_offload(
        gguf_file, context=context, kv_quant=kv_quant, gpu_free_bytes=mem[0] if mem else None
    )
    cm = plan.get("cpu_moe")
    return (
        int(plan.get("n_layers") or 0)
        if cm is True
        else (int(cm) if isinstance(cm, int) and cm > 0 else 0)
    )


def _assemble_lora_gguf_doc(
    active: Sequence[Any],
    base_res: tuple[list[list[int]], list[str], list[bool], list[dict[str, Any]]],
    lora_res: tuple[list[list[int]], list[str], list[bool], list[dict[str, Any]]],
    *,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    from actuator.compress._gguf_io import kv_get
    from actuator.eval import sanity as eval_sanity, stats as eval_stats

    b_seqs, b_texts, b_eos, b_tim = base_res
    l_seqs, l_texts, l_eos, l_tim = lora_res
    base_p = cfg["base_p"]
    lora_p = cfg["lora_p"]
    lhdr = cfg["lhdr"]
    max_tok = int(cfg["max_tok"])
    eval_ctx = int(cfg["eval_ctx"])
    n = len(active)
    changed = sum(1 for b, a in zip(b_seqs, l_seqs, strict=True) if b != a)
    full_eos = max_tok >= 128 or all(b_eos)
    bh = [
        not eval_sanity.inspect_reply(t, eos_stopped=e if full_eos else None)["failed"]
        for t, e in zip(b_texts, b_eos, strict=True)
    ]
    lh = [
        not eval_sanity.inspect_reply(t, eos_stopped=e if full_eos else None)["failed"]
        for t, e in zip(l_texts, l_eos, strict=True)
    ]
    pv: dict[str, Any] = {
        "generation_health": {
            "n": n,
            "base_passed": sum(bh),
            "lora_passed": sum(lh),
            "base_rate": sum(bh) / n,
            "lora_rate": sum(lh) / n,
            "base_wilson_ci": list(eval_stats.wilson_interval(sum(bh), n)),
            "lora_wilson_ci": list(eval_stats.wilson_interval(sum(lh), n)),
            "statistics": eval_stats.paired_verdict_statistics(bh, lh),
        }
    }
    task_reg = False
    scorer = cfg.get("scorer")
    if scorer is not None:
        bs = [scorer(p, t) for p, t in zip(active, b_texts, strict=True)]
        ls = [scorer(p, t) for p, t in zip(active, l_texts, strict=True)]
        if eval_stats.is_binary_outcomes(bs, ls):
            ts = eval_stats.paired_verdict_statistics(bs, ls)
            task_reg = bool(
                ts
                and eval_stats.significant_regression(
                    better=int(ts["gains"]), worse=int(ts["losses"])
                )
            )
            pv["task"] = {
                "kind": "binary",
                "n": n,
                "base_hits": sum(bool(x) for x in bs),
                "lora_hits": sum(bool(x) for x in ls),
                "base_rate": sum(bool(x) for x in bs) / n,
                "lora_rate": sum(bool(x) for x in ls) / n,
                "statistics": ts,
                "significant_improvement": bool(
                    ts
                    and eval_stats.significant_improvement(
                        better=int(ts["gains"]), worse=int(ts["losses"])
                    )
                ),
                "significant_regression": task_reg,
            }
        else:
            cs = eval_stats.continuous_paired_test([float(x) for x in bs], [float(x) for x in ls])
            task_reg = bool(eval_stats.continuous_significant_regression(cs))
            pv["task"] = {
                "kind": "continuous",
                "n": n,
                "base_mean": math.fsum(float(x) for x in bs) / n,
                "lora_mean": math.fsum(float(x) for x in ls) / n,
                "statistics": cs,
                "significant_improvement": bool(eval_stats.continuous_significant_improvement(cs)),
                "significant_regression": task_reg,
            }
    bs_sp = _m._aggregate_rollout_speed(b_tim)
    ls_sp = _m._aggregate_rollout_speed(l_tim)
    ratio = (
        (ls_sp["generated_tokens_per_second"] / bs_sp["generated_tokens_per_second"])
        if (bs_sp["generated_tokens_per_second"] and ls_sp["generated_tokens_per_second"])
        else None
    )
    san = _m.evaluate_rollout_sanity(
        b_texts, l_texts, eos_ref=b_eos, eos_quant=l_eos, rollout_tokens=max_tok
    )
    doc: dict[str, Any] = {
        "schema": _m.SCHEMA,
        "runtime": "gguf-lora",
        "base_gguf": _m._identity(base_p, format_name="gguf"),
        "lora_gguf": _m._identity(lora_p, format_name="lora-gguf"),
        "lora_metadata": {
            "architecture": kv_get(lhdr, "general.architecture"),
            "alpha": kv_get(lhdr, "adapter.lora.alpha"),
            "tensor_count": lhdr.tensor_count,
            "base_gguf_provenance": kv_get(lhdr, "adapter.actuator.base_gguf"),
        },
        "context": eval_ctx,
        "max_tokens": max_tok,
        "n_prompts": n,
        "rollout_comparison": _m.compute_rollout_divergence(b_seqs, l_seqs, rollout_tokens=max_tok),
        "adapter_effect": {"n_prompts": n, "changed_prompts": changed, "change_rate": changed / n},
        "sanity": san,
        "paired_verdict": pv,
        "speed": {"base": bs_sp, "lora": ls_sp, "lora_vs_base_gen_ratio": ratio},
        "verdict": "passed" if (san["passed"] and not task_reg) else "failed",
        "outputs": [
            {
                "prompt": p,
                "base_text": bt,
                "lora_text": lt,
                "base_eos": be,
                "lora_eos": le,
                "changed": b != a,
            }
            for p, bt, lt, be, le, b, a in zip(
                active, b_texts, l_texts, b_eos, l_eos, b_seqs, l_seqs, strict=True
            )
        ],
    }
    if cfg.get("kv_str") is not None:
        doc["kv_quant"] = cfg["kv_str"]
    if cfg.get("cpu_moe") is not None:
        doc["cpu_moe"] = cfg["cpu_moe"]
    return doc


def judge_lora_gguf(base_gguf: str | Path, lora_gguf: str | Path, **options: Any) -> dict[str, Any]:
    """Paired ``base.gguf`` vs ``base.gguf + --lora adapter.gguf`` verdict via sequential ``llama-server``."""
    bad = sorted(set(options) - _LORA_GGUF_OPTS)
    if bad:
        raise TypeError(f"judge_lora_gguf() got unexpected keyword argument(s): {', '.join(bad)}")
    from actuator.compress._gguf_io import kv_get, read_gguf_header

    base_p = Path(base_gguf).expanduser().absolute()
    lora_p = Path(lora_gguf).expanduser().absolute()
    if not base_p.is_file() or not lora_p.is_file():
        raise ActuatorRefusal(
            f"{_m._NOT_COMPARED}: base or LoRA GGUF missing ({base_p}, {lora_p}).",
            code="incompatible_block",
        )
    lhdr = read_gguf_header(lora_p)
    if kv_get(lhdr, "general.type") != "adapter" or kv_get(lhdr, "adapter.type") != "lora":
        raise ActuatorRefusal(
            f"{_m._NOT_COMPARED}: {lora_p.name} is not a llama.cpp LoRA adapter GGUF.",
            code="incompatible_block",
        )
    max_tok = int(options.get("max_tokens", 128))
    if max_tok <= 0:
        raise ActuatorRefusal(f"{_m._NOT_COMPARED}: max_tokens must be positive.")
    kv_str = (
        str(nv)
        if (nv := _m._normalize_kv_quant("gguf", options.get("kv_quant"))) is not None
        else None
    )
    eval_ctx = max(int(options.get("context", _m.CONTEXT)), max_tok + 256)
    cpu_moe = _resolve_gguf_cpu_moe(
        options.get("cpu_moe"), base_p, context=eval_ctx, kv_quant=kv_str, allocation=None
    )
    tools_root = (
        Path(options["tools_dir"]).expanduser().absolute() if options.get("tools_dir") else None
    )
    server_bin = resolve_llama_server_bin(tools_dir=tools_root, auto_install=False)
    run_path = Path(options["run_dir"]).expanduser().absolute() if options.get("run_dir") else None
    raw_prompts = options.get("prompts")
    if raw_prompts is not None:
        active = [
            q
            for it in raw_prompts
            if (
                q := (
                    it
                    if isinstance(it, str)
                    else (
                        _m._rollout_question(it)
                        if isinstance(it, Mapping)
                        else [dict(t) for t in it if isinstance(t, Mapping)]
                    )
                )
            )
            and (q.strip() if isinstance(q, str) else bool(q))
        ]
    elif options.get("data_file") is not None or run_path is not None:
        active = list(
            _m._load_eval_rows(run_path, options.get("data_file"), options.get("calibration_file"))[
                3
            ]
        )
    else:
        active = list(_DEFAULT_LORA_GGUF_PROMPTS)
    active = active[: max(1, int(options.get("max_prompts", 16)))]
    if not active:
        raise ActuatorRefusal(f"{_m._NOT_COMPARED}: no non-empty prompts provided.")
    out = Path(options["output_dir"]).expanduser().absolute() if options.get("output_dir") else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    b_tim: list[dict[str, Any]] = []
    l_tim: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(
        prefix=".actuator-lora-judge-", dir=out or lora_p.parent
    ) as work:
        started = Path(work) / "tools"
        started.mkdir()
        b_seqs, b_texts, b_eos = run_llama_server_rollouts(
            server_bin,
            base_p,
            active,
            rollout_tokens=max_tok,
            eval_context=eval_ctx,
            kv_quant=kv_str,
            cpu_moe=cpu_moe,
            log=options.get("log"),
            cwd=started,
            options={
                "template_kwargs": options.get("template_kwargs"),
                "startup_timeout": options.get("startup_timeout"),
                "timings_out": b_tim,
            },
        )
        l_seqs, l_texts, l_eos = run_llama_server_rollouts(
            server_bin,
            base_p,
            active,
            rollout_tokens=max_tok,
            eval_context=eval_ctx,
            kv_quant=kv_str,
            cpu_moe=cpu_moe,
            log=options.get("log"),
            cwd=started,
            options={
                "template_kwargs": options.get("template_kwargs"),
                "startup_timeout": options.get("startup_timeout"),
                "lora_gguf": lora_p,
                "timings_out": l_tim,
            },
        )
    doc = _assemble_lora_gguf_doc(
        active,
        (b_seqs, b_texts, b_eos, b_tim),
        (l_seqs, l_texts, l_eos, l_tim),
        cfg={
            "base_p": base_p,
            "lora_p": lora_p,
            "lhdr": lhdr,
            "max_tok": max_tok,
            "eval_ctx": eval_ctx,
            "kv_str": kv_str,
            "cpu_moe": cpu_moe,
            "scorer": options.get("scorer"),
        },
    )
    if out is not None:
        _m._write_quantized_json(out, doc)
    return doc
