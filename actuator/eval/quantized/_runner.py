"""Unified <=2-load quantized evaluation runner across GGUF, MLX, vLLM, and TorchAO."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.quantized import _metrics as _m
from actuator.eval.quantized._runner_backends import (
    _assemble_torch_vllm_doc as _assemble_torch_vllm_doc,
    _judge_mlx,
    _judge_torch_or_vllm,
    _run_vllm_eval_pass as _run_vllm_eval_pass,
    _vllm_disabled_kernels as _vllm_disabled_kernels,
)
from actuator.eval.quantized._runner_gguf import (
    _DEFAULT_LORA_GGUF_PROMPTS as _DEFAULT_LORA_GGUF_PROMPTS,
    _HEADER,
    _JUDGE_EXPORT_OPTS,
    _LORA_GGUF_OPTS as _LORA_GGUF_OPTS,
    _NAMED,
    _REQUIRED as _REQUIRED,
    _SHORT,
    _STATISTICS as _STATISTICS,
    _bench_speed as _bench_speed,
    _gguf_flags as _gguf_flags,
    _load_agent_workload,
    _prepare_gguf_reference,
    _resolve_gguf_cpu_moe,
    _run_needles_on_chat,
    _run_tool,
    _score_gguf_kld_file,
    _tool,
    _validate_gguf_cpu_moe,
    judge_lora_gguf as judge_lora_gguf,
)
from actuator.eval.quantized._sessions import LlamaEvalSession, vllm_max_lora_rank
from actuator.runtime.llama_server import build_llama_server_argv, resolve_llama_server_bin


def judge_export(
    run_dir: str | Path | None, files: Sequence[str | Path], **options: Any
) -> dict[str, Any]:
    """Judge quantized GGUF files against the 16-bit reference using at most 2 server loads (1 ref + 1 quant)."""
    bad = sorted(set(options) - _JUDGE_EXPORT_OPTS)
    if bad:
        raise TypeError(f"judge_export() got unexpected keyword argument(s): {', '.join(bad)}")
    run_path = None if run_dir is None else Path(run_dir).absolute()
    quantized = [Path(f).absolute() for f in files]
    if not quantized:
        raise ActuatorRefusal(f"{_m._NOT_COMPARED}: no file was given.")
    context = int(options.get("context", _m.CONTEXT))
    eval_ctx = _m._safe_eval_context(context)
    kv_str = (
        str(nv)
        if (nv := _m._normalize_kv_quant("gguf", options.get("kv_quant"))) is not None
        else None
    )
    raw_cpu_moe = _validate_gguf_cpu_moe(options.get("cpu_moe"))
    run_kld = bool(options.get("run_kld", True))
    lc_on = bool(options.get("long_context", False))
    ag_on = bool(options.get("agent_eval", False))
    rollout_check = bool(options.get("rollout_check", False))
    speed = bool(options.get("speed", True))
    verbose = bool(options.get("verbose", True))
    tools_dir = (
        Path(options["tools_dir"]).absolute() if options.get("tools_dir") is not None else None
    )
    log = options.get("log")
    lc_lengths = (
        _m.resolve_long_context_lengths(options.get("long_context_lengths"), max_context=context)
        if lc_on
        else None
    )
    ag_envs = _m.resolve_agent_envs(options.get("agent_envs")) if ag_on else None
    out = (
        Path(options["out_dir"]).absolute()
        if options.get("out_dir") is not None
        else quantized[0].parent
    )
    out.mkdir(parents=True, exist_ok=True)
    ref_m = options.get("reference_model")
    model = (
        _m._unwrap_reference_dir(Path(ref_m).expanduser().absolute())
        if ref_m is not None
        else (
            (
                u
                if (u := _m._unwrap_reference_dir(run_path)) != run_path
                else run_path / "export-native"
            )
            if run_path is not None
            else None
        )
    )
    base_in = Path(options["base"]).absolute() if options.get("base") is not None else None
    if base_in is None and model is None:
        raise ActuatorRefusal(f"{_m._NOT_COMPARED}: pass base, reference_model, or run_dir.")

    perplexity = _tool("llama-perplexity", tools_dir=tools_dir) if run_kld else None
    bench = _tool("llama-bench", tools_dir=tools_dir) if (run_kld and speed) else None
    need_srv = (run_kld and rollout_check) or lc_on or ag_on
    server_bin = (
        resolve_llama_server_bin(tools_dir=tools_dir, auto_install=False) if need_srv else None
    )

    row_objs = []
    text = ""
    rows = 0
    if run_kld:
        row_objs, text, _, _ = _m._load_eval_rows(
            run_path, options.get("data_file"), options.get("calibration_file")
        )
        rows = len(row_objs)
    rtok = int(options.get("rollout_tokens", 32))
    max_rp = max(1, int(options.get("max_rollout_prompts", 16)))
    active_prompts: list[str | list[dict[str, Any]]] = []
    template_kwargs: dict[str, Any] | None = None
    if run_kld and rollout_check:
        chosen = (
            [str(p) for p in options["rollout_prompts"]]
            if options.get("rollout_prompts") is not None
            else [_m._rollout_question(r) for r in row_objs]
        )
        active_prompts = [p for p in chosen if (p.strip() if isinstance(p, str) else p)][:max_rp]
        if any(not isinstance(p, str) for p in active_prompts):
            th = _m._rollout_thinking(model, row_objs)
            if th is not None:
                template_kwargs = {"enable_thinking": th}
    ref_cal = (
        (_m._short_chunks(text)[:64] or [text])
        if text.strip()
        else ["The quick brown fox jumps over the lazy dog. 0123456789"]
    )

    judged = []
    resolved_cms = []
    lc_doc = None
    ag_doc = None
    probes, loaded_envs = (
        _load_agent_workload(ag_envs, options.get("max_agent_tasks")) if ag_envs else ([], [])
    )
    needles_n = int(options.get("needles_per_length", _m.DEFAULT_NEEDLES_PER_LENGTH))
    srv_ctx = max(
        [
            context,
            *(lc_lengths or ()),
            *([eval_ctx + rtok + 128] if active_prompts else ()),
            *([max(4096, context)] if ag_on else ()),
        ]
    )
    plan_ctx = srv_ctx if need_srv else max([context, *(lc_lengths or ())])

    with tempfile.TemporaryDirectory(
        prefix=".actuator-judge-", dir=out, ignore_cleanup_errors=True
    ) as work_s:
        work = Path(work_s)
        started = Path(work_s) / "tools"
        started.mkdir()
        corpus = work / "unseen.txt"
        logits = work / "base.kld"
        base, untrimmed, made = _prepare_gguf_reference(
            base_in,
            model,
            run_path,
            work,
            started,
            ctx={
                "tools_dir": tools_dir,
                "log": log,
                "verbose": verbose,
                "vocab_trim": options.get("vocab_trim"),
                "untrimmed_base": Path(options["untrimmed_base"]).absolute()
                if options.get("untrimmed_base")
                else None,
                "kept_token_ids": options.get("kept_token_ids"),
                "ref_cal_texts": ref_cal,
                "prune_experts": options.get("prune_experts"),
                "base_given": bool(options.get("base_given", False)),
            },
        )
        corpus.write_text(text, encoding="utf-8")
        vt_doc = (
            (
                {
                    **dict(options["vocab_trim"]),
                    "kld_scope": "reduced_vocabulary_only",
                    **(
                        _m._vocab_trim_coverage(
                            untrimmed_base=untrimmed,
                            trimmed_base=base,
                            corpus=corpus,
                            text=text,
                            kept_token_ids=options["kept_token_ids"],
                            tools_dir=tools_dir,
                            log=log,
                            cwd=started,
                        )
                        if (untrimmed and options.get("kept_token_ids") is not None)
                        else {}
                    ),
                }
            )
            if options.get("vocab_trim") is not None
            else None
        )
        pe_doc = (
            (
                {
                    **dict(options["prune_experts"]),
                    "kld_scope": "reduced_vocabulary_only_against_unpruned_16bit"
                    if vt_doc
                    else "combined_pruning_and_quantization_against_unpruned_16bit",
                }
            )
            if options.get("prune_experts") is not None
            else None
        )
        reference = _m._identity(base, format_name="gguf")

        # PASS 1 (Reference): KLD base logits + single live llama-server for rollouts + long-context + agent!
        if run_kld:
            assert perplexity is not None
            saved = "\n".join(
                _run_tool(
                    [
                        str(perplexity),
                        "-m",
                        str(base),
                        "-f",
                        str(corpus),
                        "-c",
                        str(eval_ctx),
                        "--kl-divergence-base",
                        str(logits),
                    ],
                    log,
                    started,
                )
            )
            short = _SHORT.search(saved)
            if short or not logits.is_file() or logits.stat().st_size <= _HEADER:
                need, have = (
                    (int(short.group(1)), int(short.group(2))) if short else (2 * eval_ctx, 0)
                )
                raise ActuatorRefusal(
                    f"{_m._NOT_COMPARED}: needs at least {need:,} tokens (got {have:,}).",
                    facts={"rows": rows, "tokens": have if short else None, "needed": need},
                )

        ref_seqs = []
        ref_texts = []
        ref_eos = []
        cases: list[_m.NeedleCase] | None = None
        ref_lc: list[dict[str, Any]] | None = None
        ref_probes = []
        ref_envs = {}
        if need_srv and server_bin is not None:
            with LlamaEvalSession(
                server_bin, base, context=srv_ctx, kv_quant=None, cpu_moe=None, cwd=started, log=log
            ) as srv:
                if active_prompts:
                    ref_seqs, ref_texts, ref_eos = srv.rollouts(
                        active_prompts, rollout_tokens=rtok, template_kwargs=template_kwargs
                    )
                if lc_on and lc_lengths is not None:
                    tok_fn = srv.count_tokens if srv.probe_tokenize() else None
                    cases = _m.generate_needle_cases(
                        lc_lengths,
                        needles_per_length=needles_n,
                        token_counter=tok_fn,
                        max_context=lc_lengths[-1],
                    )
                    ref_lc = _run_needles_on_chat(
                        cases,
                        lambda msgs, mt: srv.chat(
                            msgs, max_tokens=mt, template_kwargs={"enable_thinking": False}
                        ),
                    )
                if ag_on:
                    ref_probes, ref_envs = _m._run_agent_pass_via_chat_fn(
                        lambda msgs, mt: srv.chat(
                            msgs, max_tokens=mt, template_kwargs={"enable_thinking": False}
                        )["text"],
                        probes=probes,
                        loaded_envs=loaded_envs,
                    )

        # PASS 2 (Quantized): KLD + single live llama-server per quantized file for rollouts + long-context + agent!
        single_file = len(quantized) == 1
        for path in quantized:
            f_cm = _resolve_gguf_cpu_moe(
                raw_cpu_moe,
                path,
                context=plan_ctx,
                kv_quant=kv_str,
                allocation=options.get("allocation") if single_file else None,
                allow_mask_file=single_file,
            )
            if f_cm is not None:
                resolved_cms.append(f_cm)
            entry = (
                _score_gguf_kld_file(
                    path,
                    perplexity=perplexity,
                    bench=bench,
                    logits=logits,
                    ctx={
                        "eval_context": eval_ctx,
                        "kv_str": kv_str,
                        "cpu_moe": f_cm,
                        "rows": rows,
                        "log": log,
                        "cwd": started,
                        "verbose": verbose,
                        "vocab_trim_doc": vt_doc,
                        "prune_experts_doc": pe_doc,
                    },
                )
                if (run_kld and perplexity is not None)
                else {
                    "file": path.name,
                    "artifact": _m._identity(path, format_name="gguf"),
                    "type": m.group(1) if (m := _NAMED.match(path.name)) else None,
                }
            )
            if f_cm is not None:
                entry["cpu_moe"] = f_cm
            if server_bin is not None and (active_prompts or lc_on or ag_on):
                with LlamaEvalSession(
                    server_bin,
                    path,
                    context=srv_ctx,
                    kv_quant=kv_str,
                    cpu_moe=f_cm,
                    cwd=started,
                    log=log,
                ) as srv:
                    if active_prompts:
                        q_seqs, q_texts, q_eos = srv.rollouts(
                            active_prompts, rollout_tokens=rtok, template_kwargs=template_kwargs
                        )
                        entry["divergence_at_32"] = _m.compute_rollout_divergence(
                            ref_seqs, q_seqs, rollout_tokens=rtok
                        )
                        entry["sanity"] = _m.evaluate_rollout_sanity(
                            ref_texts,
                            q_texts,
                            eos_ref=ref_eos,
                            eos_quant=q_eos,
                            rollout_tokens=rtok,
                        )
                    if lc_on and lc_lengths is not None:
                        if cases is None:
                            cases = _m.generate_needle_cases(
                                lc_lengths,
                                needles_per_length=needles_n,
                                token_counter=srv.count_tokens if srv.probe_tokenize() else None,
                                max_context=lc_lengths[-1],
                            )
                        q_lc = _run_needles_on_chat(
                            cases,
                            lambda msgs, mt: srv.chat(
                                msgs, max_tokens=mt, template_kwargs={"enable_thinking": False}
                            ),
                        )
                        entry["long_context_recall"] = _m.summarize_long_context_results(
                            runtime="gguf",
                            kv_quant=kv_str,
                            cpu_moe=f_cm,
                            serving_flags=build_llama_server_argv(
                                server_bin.name,
                                path.name,
                                port=0,
                                context=srv_ctx,
                                kv_quant=kv_str,
                                cpu_moe=f_cm,
                            ),
                            cases=cases,
                            quant_outcomes=q_lc,
                            ref_outcomes=ref_lc,
                        )
                    if ag_on and ag_envs is not None:
                        q_probes, q_envs = _m._run_agent_pass_via_chat_fn(
                            lambda msgs, mt: srv.chat(
                                msgs, max_tokens=mt, template_kwargs={"enable_thinking": False}
                            )["text"],
                            probes=probes,
                            loaded_envs=loaded_envs,
                        )
                        entry["agent_verdict"] = _m._assemble_agent_verdict(
                            "gguf", kv_str, f_cm, ag_envs, ref_probes, q_probes, ref_envs, q_envs
                        )
            judged.append(entry)
    if len(judged) == 1:
        lc_doc = judged[0].get("long_context_recall")
        ag_doc = judged[0].get("agent_verdict")
    uniq_cm = list(dict.fromkeys(resolved_cms))
    top_cm: int | str | None = uniq_cm[0] if len(uniq_cm) == 1 else ("auto" if uniq_cm else None)

    run_name = run_path.resolve().name if run_path is not None else None
    ref_label = (
        f"{run_name}/{model.name}" if (run_name and model) else (model.name if model else base.name)
    )
    doc: dict[str, Any] = {
        "schema": _m.SCHEMA,
        "runtime": "gguf",
        "run": run_name,
        "reference": {"model": ref_label, "made": made, "artifact": reference},
        "rows": rows,
        "context": eval_ctx,
        "eval_context": eval_ctx,
        "files": judged,
    }
    if context != eval_ctx:
        doc["requested_context"] = context
    for k, v in (
        ("kv_quant", kv_str),
        ("cpu_moe", top_cm),
        (
            "allocation",
            dict(options["allocation"]) if options.get("allocation") is not None else None,
        ),
        ("vocab_trim", vt_doc),
        ("prune_experts", pe_doc),
        ("long_context_recall", lc_doc),
        ("agent_verdict", ag_doc),
    ):
        if v is not None:
            doc[k] = v
    if active_prompts and server_bin is not None:
        chats = sum(1 for p in active_prompts if not isinstance(p, str))
        doc["rollouts"] = {
            "prompts": len(active_prompts),
            "chat_template": chats,
            "text": len(active_prompts) - chats,
            "template_kwargs": template_kwargs,
        }
    _m._write_quantized_json(out, doc)
    return doc


_JUDGE_ARTIFACT_OPTS = frozenset(
    {
        "reference_path",
        "out_dir",
        "runtime",
        "run_dir",
        "data_file",
        "calibration_file",
        "kv_quant",
        "context",
        "cpu_moe",
        "rollout_tokens",
        "max_rollout_prompts",
        "max_kld_rows",
        "speed",
        "verbose",
        "tools_dir",
        "log",
        "allocation",
        "run_kld",
        "long_context",
        "long_context_lengths",
        "needles_per_length",
        "agent_eval",
        "agent_envs",
        "max_agent_tasks",
        "vllm_base_url",
        "adapter_path",
        "vocab_trim",
        "untrimmed_base",
        "kept_token_ids",
    }
)


def judge_artifact(quantized_path: str | Path, **options: Any) -> dict[str, Any]:
    """Unified cross-runtime quantized verdict across ``gguf``, ``mlx``, ``vllm``, and ``torchao`` (<= 2 model loads)."""
    bad = sorted(set(options) - _JUDGE_ARTIFACT_OPTS)
    if bad:
        raise TypeError(f"judge_artifact() got unexpected keyword argument(s): {', '.join(bad)}")
    if "reference_path" not in options or "out_dir" not in options:
        raise TypeError(
            "judge_artifact() requires keyword arguments 'reference_path' and 'out_dir'"
        )
    q_path = Path(quantized_path).expanduser().absolute()
    ref_path = Path(options["reference_path"]).expanduser().absolute()
    out = Path(options["out_dir"]).expanduser().absolute()
    out.mkdir(parents=True, exist_ok=True)
    if not q_path.exists() or not ref_path.exists():
        raise ActuatorRefusal(
            f"{_m._NOT_COMPARED}: quantized or reference artifact not found ({q_path}, {ref_path})."
        )
    ref_path = _m._unwrap_reference_dir(ref_path)
    runtime = str(options.get("runtime", "auto")).strip().lower()
    runtime = _m.detect_runtime(q_path) if runtime == "auto" else runtime
    if runtime not in _m.RUNTIMES:
        raise ActuatorRefusal(
            (
                f"{_m._NOT_COMPARED}: unknown runtime {runtime!r}; expected auto or "
                f"{', '.join(_m.RUNTIMES)}."
            )
        )
    context = int(options.get("context", _m.CONTEXT))
    eval_ctx = _m._safe_eval_context(context)
    norm_kv = _m._normalize_kv_quant(runtime, options.get("kv_quant"))

    adapter_p = adapter_info = adapter_rank = None
    if options.get("adapter_path") is not None:
        adapter_p, adapter_info, adapter_rank = _m._validate_and_inspect_adapter(
            options["adapter_path"]
        )
        if runtime != "vllm":
            raise ActuatorRefusal(
                (
                    f"{_m._NOT_COMPARED}: PEFT/EoRA adapter evaluation is supported only for "
                    "runtime='vllm'."
                ),
                code="compat_conflict",
            )
        if options.get("vllm_base_url") and str(options["vllm_base_url"]).strip():
            raise ActuatorRefusal(
                (
                    f"{_m._NOT_COMPARED}: cannot evaluate PEFT/EoRA adapter against external "
                    "vLLM server."
                ),
                code="compat_conflict",
            )
        adapter_rank = vllm_max_lora_rank(adapter_rank)

    lc_on = bool(options.get("long_context", False))
    ag_on = bool(options.get("agent_eval", False))
    lc_lengths = (
        _m.resolve_long_context_lengths(options.get("long_context_lengths"), max_context=context)
        if lc_on
        else None
    )
    ag_envs = _m.resolve_agent_envs(options.get("agent_envs")) if ag_on else None
    run_path = Path(options["run_dir"]).expanduser().absolute() if options.get("run_dir") else None
    run_name = run_path.resolve().name if run_path else None

    if runtime == "gguf":
        files = [q_path] if q_path.is_file() else sorted(q_path.glob("*.gguf"))
        if not files:
            raise ActuatorRefusal(f"{_m._NOT_COMPARED}: no .gguf files found in {q_path}.")
        eff_vt = options.get("vocab_trim")
        eff_ids = options.get("kept_token_ids")
        if eff_vt is None or eff_ids is None:
            mf = (q_path.parent if q_path.is_file() else q_path) / "vocab_trim_meta.json"
            if (mf).is_file():
                try:
                    loaded_vt = json.loads(mf.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise ActuatorRefusal(
                        f"{_m._NOT_COMPARED}: unreadable {mf.name}: {exc}"
                    ) from exc
                if isinstance(loaded_vt, Mapping):
                    eff_vt = (
                        {k: v for k, v in loaded_vt.items() if k != "kept_token_ids"}
                        if eff_vt is None
                        else eff_vt
                    )
                    eff_ids = (
                        [int(i) for i in loaded_vt["kept_token_ids"]]
                        if (eff_ids is None and isinstance(loaded_vt.get("kept_token_ids"), list))
                        else eff_ids
                    )
        base_gguf = (
            ref_path if (ref_path.is_file() and ref_path.suffix.lower() == ".gguf") else None
        )
        return judge_export(
            run_path,
            files,
            base=base_gguf,
            reference_model=None if base_gguf else ref_path,
            speed=bool(options.get("speed", True)),
            verbose=bool(options.get("verbose", True)),
            tools_dir=options.get("tools_dir"),
            log=options.get("log"),
            data_file=options.get("data_file"),
            calibration_file=options.get("calibration_file"),
            kv_quant=str(norm_kv) if norm_kv is not None else None,
            context=context,
            cpu_moe=options.get("cpu_moe"),
            rollout_tokens=int(options.get("rollout_tokens", 32)),
            max_rollout_prompts=int(options.get("max_rollout_prompts", 16)),
            rollout_check=True,
            allocation=options.get("allocation"),
            out_dir=out,
            base_given=base_gguf is not None,
            run_kld=bool(options.get("run_kld", True)),
            long_context=lc_on,
            long_context_lengths=lc_lengths,
            needles_per_length=int(
                options.get("needles_per_length", _m.DEFAULT_NEEDLES_PER_LENGTH)
            ),
            agent_eval=ag_on,
            agent_envs=ag_envs,
            max_agent_tasks=options.get("max_agent_tasks"),
            vocab_trim=eff_vt,
            untrimmed_base=options.get("untrimmed_base"),
            kept_token_ids=eff_ids,
        )

    run_kld = bool(options.get("run_kld", True))
    row_objs = []
    row_texts = []
    prompts = []
    if run_kld:
        row_objs, _, row_texts, prompts = _m._load_eval_rows(
            run_path, options.get("data_file"), options.get("calibration_file")
        )
    shared = {
        **options,
        "run_name": run_name,
        "eval_ctx": eval_ctx,
        "context": context,
        "norm_kv": norm_kv,
        "kv_str": str(norm_kv) if norm_kv is not None else None,
        "run_kld": run_kld,
        "long_context": lc_on,
        "agent_eval": ag_on,
        "lc_lengths": lc_lengths,
        "ag_envs": ag_envs,
        "row_objs": row_objs,
        "row_texts": row_texts,
        "prompts": prompts,
        "rollout_tokens": int(options.get("rollout_tokens", 32)),
        "speed": bool(options.get("speed", True)),
        "verbose": bool(options.get("verbose", True)),
        "adapter_path": adapter_p,
        "adapter_info": adapter_info,
        "adapter_rank": adapter_rank,
    }
    return (
        _judge_mlx(q_path, ref_path, out, opts=shared)
        if runtime == "mlx"
        else _judge_torch_or_vllm(q_path, ref_path, out, runtime=runtime, opts=shared)
    )


def evaluate_long_context_recall(
    quantized_path: str | Path,
    *,
    runtime: str,
    reference_path: str | Path | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Standalone KV-matched long-context passkey recall delegating to unified <=2-load sessions."""
    q_path = Path(quantized_path).expanduser().absolute()
    ref_path = Path(reference_path).expanduser().absolute() if reference_path is not None else None
    lengths = _m.resolve_long_context_lengths(
        options.get("long_context_lengths"), max_context=options.get("context")
    )
    needles_n = int(options.get("needles_per_length", _m.DEFAULT_NEEDLES_PER_LENGTH))
    rt = str(runtime).strip().lower()
    kv_quant = options.get("kv_quant")
    if ref_path is not None:
        with tempfile.TemporaryDirectory(
            prefix=".actuator-lc-", dir=options.get("out_dir"), ignore_cleanup_errors=True
        ) as tmp:
            doc = judge_artifact(
                q_path,
                reference_path=ref_path,
                out_dir=tmp,
                runtime=rt,
                run_kld=False,
                long_context=True,
                long_context_lengths=lengths,
                needles_per_length=needles_n,
                context=lengths[-1],
                kv_quant=kv_quant,
                cpu_moe=options.get("cpu_moe"),
                tools_dir=options.get("tools_dir"),
                log=options.get("log"),
                vllm_base_url=options.get("vllm_base_url"),
                adapter_path=options.get("adapter_path"),
                verbose=bool(options.get("verbose", True)),
            )
            if "long_context_recall" not in doc:
                raise ActuatorRefusal(
                    (
                        "Pass a single quantized artifact to evaluate_long_context_recall(), "
                        "or use judge_artifact() for multi-file directories."
                    )
                )
            return dict(doc["long_context_recall"])
    if rt == "gguf":
        srv_bin = resolve_llama_server_bin(tools_dir=options.get("tools_dir"), auto_install=False)
        kv_str = str(kv_quant).strip().lower() if kv_quant is not None else None
        cm = _resolve_gguf_cpu_moe(
            options.get("cpu_moe"), q_path, context=lengths[-1], kv_quant=kv_str, allocation=None
        )
        with tempfile.TemporaryDirectory(
            prefix=".actuator-lc-", dir=options.get("out_dir"), ignore_cleanup_errors=True
        ) as tmp:
            cwd = Path(tmp) / "tools"
            cwd.mkdir()
            with LlamaEvalSession(
                srv_bin,
                q_path,
                context=lengths[-1],
                kv_quant=kv_str,
                cpu_moe=cm,
                cwd=cwd,
                log=options.get("log"),
            ) as srv:
                cases = _m.generate_needle_cases(
                    lengths,
                    needles_per_length=needles_n,
                    token_counter=srv.count_tokens if srv.probe_tokenize() else None,
                    max_context=lengths[-1],
                )
                q_lc = _run_needles_on_chat(
                    cases,
                    lambda m, mt: srv.chat(
                        m, max_tokens=mt, template_kwargs={"enable_thinking": False}
                    ),
                )
        return _m.summarize_long_context_results(
            runtime="gguf",
            kv_quant=kv_str,
            cpu_moe=cm,
            serving_flags=build_llama_server_argv(
                srv_bin.name, q_path.name, port=0, context=lengths[-1], kv_quant=kv_str, cpu_moe=cm
            ),
            cases=cases,
            quant_outcomes=q_lc,
            ref_outcomes=None,
        )
    if rt == "mlx":
        from actuator.adapters.mlx.eval import run_mlx_prompts

        kv_b = int(kv_quant) if kv_quant is not None else None
        tc = _m._build_hf_token_counter((q_path,), template_kwargs={"enable_thinking": False})
        cases = _m.generate_needle_cases(
            lengths,
            needles_per_length=needles_n,
            token_counter=tc[0],
            message_token_counter=tc[1],
            max_context=lengths[-1],
        )
        q_gen = run_mlx_prompts(
            q_path,
            [[dict(m) for m in c.messages] for c in cases],
            max_tokens=_m._NEEDLE_MAX_TOKENS,
            kv_bits=kv_b,
            template_kwargs={"enable_thinking": False},
        )
        q_lc = [
            {
                "passed": _m.grade_passkey_reply(it["text"], c.passkey),
                "prompt_tok_s": it.get("prompt_tps"),
                "gen_tok_s": it.get("gen_tps"),
                "end_to_end_tok_s": it.get("end_to_end_tok_s"),
                "prompt_tokens": it.get("prompt_tokens"),
            }
            for c, it in zip(cases, q_gen, strict=True)
        ]
        return _m.summarize_long_context_results(
            runtime="mlx",
            kv_quant=kv_b,
            cpu_moe=None,
            serving_flags=[
                "mlx_lm.stream_generate",
                f"--max-context={lengths[-1]}",
                *(["--kv-bits", str(kv_b)] if kv_b is not None else []),
            ],
            cases=cases,
            quant_outcomes=q_lc,
            ref_outcomes=None,
        )
    raise ActuatorRefusal(
        f"Standalone long-context evaluation for runtime={rt!r} requires reference_path."
    )


def evaluate_agent_verdict(
    quantized_path: str | Path, *, reference_path: str | Path, runtime: str, **options: Any
) -> dict[str, Any]:
    """Standalone paired tool-call JSON + probes/envs verdict delegating to unified <=2-load sessions."""
    with tempfile.TemporaryDirectory(
        prefix=".actuator-ag-", dir=options.get("out_dir"), ignore_cleanup_errors=True
    ) as tmp:
        doc = judge_artifact(
            quantized_path,
            reference_path=reference_path,
            out_dir=tmp,
            runtime=runtime,
            run_kld=False,
            agent_eval=True,
            agent_envs=options.get("agent_envs"),
            max_agent_tasks=options.get("max_tasks_per_env"),
            context=int(options.get("context", 4096)),
            kv_quant=options.get("kv_quant"),
            cpu_moe=options.get("cpu_moe"),
            tools_dir=options.get("tools_dir"),
            log=options.get("log"),
            vllm_base_url=options.get("vllm_base_url"),
            adapter_path=options.get("adapter_path"),
            verbose=bool(options.get("verbose", True)),
        )
        if "agent_verdict" not in doc:
            raise ActuatorRefusal(
                (
                    "Pass a single quantized artifact to evaluate_agent_verdict(), or use "
                    "judge_artifact() for multi-file directories."
                )
            )
        return dict(doc["agent_verdict"])
