"""TorchAO, vLLM, and MLX quantized evaluation backends for the unified runner."""

from __future__ import annotations

import importlib.util
import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.quantized import _metrics as _m, _runner_gguf as _rg, _sessions as _s


def _vllm_disabled_kernels(q_path: Path) -> tuple[str, ...]:
    if importlib.util.find_spec("torch") is not None:
        import torch

        if (
            torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] >= 10
            and _s._int8_activations(q_path)
        ):
            return (_s._CUTLASS_INT8,)
    return ()


def _run_vllm_eval_pass(
    model_path: Path,
    *,
    max_model_len: int,
    kv_quant: str,
    base_url: str | None,
    work: Path,
    log_path: Path,
    opts: Mapping[str, Any],
    cases: list[_m.NeedleCase] | None,
) -> tuple[
    list[list[int]],
    list[str],
    list[bool],
    list[dict[str, Any]] | None,
    list[_m.NeedleCase] | None,
    list[dict[str, Any]],
    dict[str, tuple[list[bool], list[float]]],
]:
    seqs = []
    texts = []
    eos = []
    lc_out = None
    p_out = []
    e_out = {}
    tokenizer = opts.get("tokenizer")
    active_prompts = opts.get("active_prompts") or ()
    rtok = int(opts["rtok"])
    tkw = opts.get("tkw")
    lc_on = bool(opts["lc_on"])
    lc_lengths = opts.get("lc_lengths")
    needles_n = int(opts["needles_n"])
    ag_on = bool(opts["ag_on"])
    probes = opts.get("probes") or ()
    loaded_envs = opts.get("loaded_envs") or ()
    with _s.VllmEvalSession(
        model_path,
        max_model_len=max_model_len,
        kv_quant=kv_quant,
        base_url=base_url,
        cwd=work,
        log_path=log_path,
        disabled_kernels=opts.get("disabled_kernels") or (),
        adapter_path=opts.get("adapter_path"),
        max_lora_rank=opts.get("adapter_rank"),
    ) as srv:
        if active_prompts:
            texts = [
                srv.chat(
                    [{"role": "user", "content": p}] if isinstance(p, str) else p,
                    max_tokens=rtok,
                    template_kwargs=tkw,
                )["text"]
                for p in active_prompts
            ]
            seqs = [
                [int(t) for t in tokenizer.encode(t, add_special_tokens=False)][:rtok]
                if tokenizer
                else []
                for t in texts
            ]
            eos = [len(s) < rtok for s in seqs]
        if lc_on and lc_lengths:
            if cases is None:
                st, sm = srv.probe_tokenize(template_kwargs={"enable_thinking": False})
                cases = _m.generate_needle_cases(
                    lc_lengths,
                    needles_per_length=needles_n,
                    token_counter=st,
                    message_token_counter=sm,
                    max_context=lc_lengths[-1],
                )
            lc_out = _rg._run_needles_on_chat(
                cases,
                lambda m, mt: srv.chat(
                    m,
                    max_tokens=mt,
                    template_kwargs={"enable_thinking": False},
                    measure_phases=True,
                ),
            )
        if ag_on:
            p_out, e_out = _m._run_agent_pass_via_chat_fn(
                lambda m, mt: srv.chat(
                    m, max_tokens=mt, template_kwargs={"enable_thinking": False}
                )["text"],
                probes=probes,
                loaded_envs=loaded_envs,
            )
    return seqs, texts, eos, lc_out, cases, p_out, e_out


def _run_torch_vllm_reference_pass(
    ref_path: Path, out: Path, work: Path, *, ctx: Mapping[str, Any], state: dict[str, Any]
) -> None:
    run_kld = ctx["run_kld"]
    lc_on = ctx["lc_on"]
    ag_on = ctx["ag_on"]
    ref_vllm_srv = ctx["ref_vllm_srv"]
    in_vllm = ctx["in_vllm"]
    tokenizer = ctx["tokenizer"]
    active_prompts = ctx["active_prompts"]
    rtok = ctx["rtok"]
    tkw = ctx["tkw"]
    if run_kld or (not ref_vllm_srv and (lc_on or ag_on)):
        with _s.TorchEvalSession(ref_path, runtime="hf", tokenizer=tokenizer) as sess:
            if run_kld:
                state["saved_rows"], state["nll_ref"] = sess.score_reference_kld(
                    ctx["tok_rows"], work
                )
            if active_prompts and not in_vllm and not ref_vllm_srv:
                state["ref_seqs"], state["ref_texts"], state["ref_eos"], _ = sess.greedy_rollouts(
                    active_prompts, rollout_tokens=rtok, speed=False, template_kwargs=tkw
                )
            if not ref_vllm_srv and lc_on and state["cases"] is not None:
                state["ref_lc"] = _rg._run_needles_on_chat(
                    state["cases"],
                    lambda m, mt: sess.chat_one(
                        m,
                        max_tokens=mt,
                        template_kwargs={"enable_thinking": False},
                        measure_ttft=True,
                    ),
                )
            if not ref_vllm_srv and ag_on:
                state["ref_probes"], state["ref_envs"] = _m._run_agent_pass_via_chat_fn(
                    lambda m, mt: sess.chat_one(
                        m, max_tokens=mt, template_kwargs={"enable_thinking": False}
                    )["text"],
                    probes=ctx["probes"],
                    loaded_envs=ctx["loaded_envs"],
                )
    if in_vllm and active_prompts and not ref_vllm_srv and tokenizer:
        rp = [_m._render_rollout_prompt(tokenizer, p, template_kwargs=tkw) for p in active_prompts]
        pids = [
            [int(t) for t in tokenizer(t, add_special_tokens=not tmpl)["input_ids"]]
            for t, tmpl in rp
        ]
        state["ref_seqs"], state["ref_texts"], state["ref_eos"], _, _ = _s._vllm_greedy_rollouts(
            ref_path,
            [t for t, _ in rp],
            rtok,
            end_ids=_s._end_ids(tokenizer, ref_path),
            max_model_len=max(len(x) for x in pids) + rtok + 8,
            log_path=out / "vllm-reference.log",
            opts={"prompt_token_ids": pids},
        )
    elif ref_vllm_srv:
        (
            state["ref_seqs"],
            state["ref_texts"],
            state["ref_eos"],
            state["ref_lc"],
            state["cases"],
            state["ref_probes"],
            state["ref_envs"],
        ) = _run_vllm_eval_pass(
            ref_path,
            max_model_len=ctx["srv_ctx"],
            kv_quant="auto",
            base_url=None,
            work=work,
            log_path=out / "vllm-ref.log",
            opts=ctx["vllm_pass_opts"],
            cases=state["cases"],
        )


def _run_torch_vllm_quantized_pass(
    q_path: Path,
    ref_path: Path,
    out: Path,
    work: Path,
    *,
    ctx: Mapping[str, Any],
    state: dict[str, Any],
) -> None:
    runtime = ctx["runtime"]
    run_kld = ctx["run_kld"]
    lc_on = ctx["lc_on"]
    ag_on = ctx["ag_on"]
    cand_vllm_srv = ctx["cand_vllm_srv"]
    in_vllm = ctx["in_vllm"]
    q_in_vllm = ctx["q_in_vllm"]
    tokenizer = ctx["tokenizer"]
    active_prompts = ctx["active_prompts"]
    rtok = ctx["rtok"]
    tkw = ctx["tkw"]
    kv_str = ctx["kv_str"]
    adapter_p = ctx["adapter_p"]
    adapter_rank = ctx["adapter_rank"]
    speed = ctx["speed"]
    if run_kld or (not cand_vllm_srv and (lc_on or ag_on)):
        with _s.TorchEvalSession(
            q_path,
            runtime=runtime,
            tokenizer=tokenizer,
            kv_quant=kv_str if runtime == "torchao" else None,
            adapter_path=adapter_p,
        ) as sess:
            state["obs_kv"], state["rotated"] = sess.observed_kv_dtype, sess.rotated_note
            if run_kld:
                (
                    state["kld_s"],
                    state["nll_q"],
                    state["top1"],
                    state["total_tok"],
                    state["prefill_t"],
                    state["prefill_s"],
                ) = sess.score_quantized_kld(state["saved_rows"], speed=speed)
            if active_prompts and not in_vllm and not cand_vllm_srv:
                state["q_seqs"], state["q_texts"], state["q_eos"], state["gen_tps"] = (
                    sess.greedy_rollouts(
                        active_prompts,
                        rollout_tokens=rtok,
                        speed=speed and runtime != "vllm",
                        template_kwargs=tkw,
                    )
                )
            if not cand_vllm_srv and lc_on and state["cases"] is not None:
                state["q_lc"] = _rg._run_needles_on_chat(
                    state["cases"],
                    lambda m, mt: sess.chat_one(
                        m,
                        max_tokens=mt,
                        template_kwargs={"enable_thinking": False},
                        measure_ttft=True,
                    ),
                )
            if not cand_vllm_srv and ag_on:
                state["q_probes"], state["q_envs"] = _m._run_agent_pass_via_chat_fn(
                    lambda m, mt: sess.chat_one(
                        m, max_tokens=mt, template_kwargs={"enable_thinking": False}
                    )["text"],
                    probes=ctx["probes"],
                    loaded_envs=ctx["loaded_envs"],
                )
    if q_in_vllm and (in_vllm or speed) and active_prompts and not cand_vllm_srv and tokenizer:
        rp = [_m._render_rollout_prompt(tokenizer, p, template_kwargs=tkw) for p in active_prompts]
        pids = [
            [int(t) for t in tokenizer(t, add_special_tokens=not tmpl)["input_ids"]]
            for t, tmpl in rp
        ]
        vs, vt, ve, state["prompt_tps"], state["gen_tps"] = _s._vllm_greedy_rollouts(
            q_path,
            [t for t, _ in rp],
            rtok,
            end_ids=_s._end_ids(tokenizer, ref_path),
            max_model_len=max(len(x) for x in pids) + rtok + 8,
            log_path=out / "vllm-quantized.log",
            opts={
                "kv_quant": kv_str,
                "speed": speed,
                "disabled_kernels": ctx["dis_k"],
                "prompt_token_ids": pids,
                "adapter_path": adapter_p,
                "adapter_rank": adapter_rank,
            },
        )
        if in_vllm:
            state["q_seqs"], state["q_texts"], state["q_eos"] = vs, vt, ve
    elif cand_vllm_srv:
        (
            state["q_seqs"],
            state["q_texts"],
            state["q_eos"],
            state["q_lc"],
            state["cases"],
            state["q_probes"],
            state["q_envs"],
        ) = _run_vllm_eval_pass(
            q_path,
            max_model_len=ctx["srv_ctx"],
            kv_quant=kv_str or "auto",
            base_url=ctx["vllm_url"],
            work=work,
            log_path=out / "vllm-quantized.log",
            opts={
                **ctx["vllm_pass_opts"],
                "disabled_kernels": ctx["dis_k"],
                "adapter_path": adapter_p,
                "adapter_rank": adapter_rank,
            },
            cases=state["cases"],
        )


def _judge_torch_or_vllm(
    q_path: Path, ref_path: Path, out: Path, *, runtime: str, opts: Mapping[str, Any]
) -> dict[str, Any]:
    """Unified <=2-load evaluator for TorchAO and vLLM covering KLD + rollouts + long-context + agent."""
    run_kld = bool(opts["run_kld"])
    lc_on = bool(opts["long_context"])
    ag_on = bool(opts["agent_eval"])
    kv_str = opts.get("kv_str")
    adapter_p = opts.get("adapter_path")
    adapter_rank = opts.get("adapter_rank")
    vllm_url = str(opts["vllm_base_url"]).strip() or None if opts.get("vllm_base_url") else None
    eval_ctx = int(opts["eval_ctx"])
    req_ctx = int(opts["context"])
    rtok = int(opts["rollout_tokens"])
    speed = bool(opts["speed"])
    if runtime == "vllm" and kv_str == "fp8" and vllm_url is not None and not (lc_on or ag_on):
        raise ActuatorRefusal(
            (
                f"{_m._NOT_COMPARED}: --kv-quant fp8 cannot be measured on Transformers-only "
                "KLD/rollouts when vllm_base_url is set; omit vllm_base_url for local vLLM "
                "rollouts or enable long_context/agent_eval."
            ),
            code="compat_conflict",
            facts={"runtime": "vllm", "kv_quant": "fp8", "vllm_base_url": vllm_url},
        )
    has_torch = importlib.util.find_spec("torch") is not None
    has_tf = importlib.util.find_spec("transformers") is not None
    if run_kld or runtime == "torchao":
        _s._require_torch_stack(runtime, kv_quant=kv_str, has_adapter=adapter_p is not None)
    has_vllm = False
    free = 0
    if runtime == "vllm" and has_torch and importlib.util.find_spec("vllm") is not None:
        import torch

        if torch.cuda.is_available():
            has_vllm = True
            free = torch.cuda.mem_get_info()[0]
    q_in_vllm = has_vllm and vllm_url is None and _s._fits_in_vllm(q_path, free)
    in_vllm = q_in_vllm and _s._fits_in_vllm(ref_path, free)
    cand_vllm_srv = runtime == "vllm" and (lc_on or ag_on) and (vllm_url is not None or has_vllm)
    ref_vllm_srv = runtime == "vllm" and (lc_on or ag_on) and has_vllm and vllm_url is None
    if runtime == "vllm" and kv_str == "fp8" and not (in_vllm or cand_vllm_srv):
        raise ActuatorRefusal(
            (
                f"{_m._NOT_COMPARED}: --kv-quant fp8 requires vLLM on CUDA with room for both "
                f"models (free {free / (1 << 30):.1f} GiB)."
            ),
            code="out_of_memory" if has_vllm else "hardware_unsupported",
        )
    if (lc_on or ag_on) and not ref_vllm_srv and not (has_torch and has_tf):
        raise ActuatorRefusal(
            (
                f"{_m._NOT_COMPARED}: paired reference evaluation for {ref_path.name} "
                "requires vLLM on CUDA or torch+transformers."
            ),
            code="engine_missing",
            facts={"runtime": runtime, "reference": str(ref_path)},
        )

    tokenizer = None
    if run_kld or runtime == "torchao":
        import transformers

        tokenizer = transformers.AutoTokenizer.from_pretrained(str(ref_path))
    kld_texts = [t for t in (opts.get("row_texts") or ()) if t.strip()][
        : max(1, int(opts.get("max_kld_rows", 32)))
    ]
    active_prompts = [
        ([dict(t) for t in p] if isinstance(p, Sequence) and not isinstance(p, str) else str(p))
        for p in (opts.get("prompts") or ())
        if (p.strip() if isinstance(p, str) else bool(p))
    ][: max(1, int(opts.get("max_rollout_prompts", 16)))]
    tkw = (
        {"enable_thinking": th}
        if (
            tokenizer
            and any(not isinstance(p, str) for p in active_prompts)
            and (th := _m._rollout_thinking_for_tokenizer(tokenizer, opts.get("row_objs") or ()))
            is not None
        )
        else None
    )
    lc_lengths = opts.get("lc_lengths")
    ag_envs = opts.get("ag_envs")
    probes, loaded_envs = (
        _rg._load_agent_workload(ag_envs, opts.get("max_agent_tasks")) if ag_envs else ([], [])
    )
    needles_n = int(opts.get("needles_per_length", _m.DEFAULT_NEEDLES_PER_LENGTH))
    cases = (
        _m.generate_needle_cases(
            lc_lengths,
            needles_per_length=needles_n,
            token_counter=(
                tc := _m._build_hf_token_counter(
                    (q_path, ref_path), template_kwargs={"enable_thinking": False}
                )
            )[0],
            message_token_counter=tc[1],
            max_context=lc_lengths[-1],
        )
        if (lc_on and lc_lengths)
        else None
    )
    dis_k = _vllm_disabled_kernels(q_path) if (q_in_vllm and not vllm_url) else ()
    tok_rows = (
        [
            (i, ids)
            for i, txt in enumerate(kld_texts)
            if len(
                ids := [
                    int(t)
                    for t in tokenizer(
                        txt, truncation=True, max_length=eval_ctx, add_special_tokens=True
                    )["input_ids"]
                ]
            )
            >= 2
        ]
        if (run_kld and tokenizer)
        else []
    )
    if run_kld and not tok_rows:
        raise ActuatorRefusal(f"{_m._NOT_COMPARED}: evaluation rows held fewer than 2 tokens each.")
    srv_ctx = max([*(lc_lengths or ()), *([max(4096, req_ctx)] if ag_on else ()), 4096])
    pass_ctx = {
        "runtime": runtime,
        "run_kld": run_kld,
        "lc_on": lc_on,
        "ag_on": ag_on,
        "ref_vllm_srv": ref_vllm_srv,
        "cand_vllm_srv": cand_vllm_srv,
        "in_vllm": in_vllm,
        "q_in_vllm": q_in_vllm,
        "tokenizer": tokenizer,
        "active_prompts": active_prompts,
        "rtok": rtok,
        "tkw": tkw,
        "tok_rows": tok_rows,
        "probes": probes,
        "loaded_envs": loaded_envs,
        "kv_str": kv_str,
        "adapter_p": adapter_p,
        "adapter_rank": adapter_rank,
        "speed": speed,
        "dis_k": dis_k,
        "vllm_url": vllm_url,
        "srv_ctx": srv_ctx,
        "vllm_pass_opts": {
            "tokenizer": tokenizer,
            "active_prompts": active_prompts,
            "rtok": rtok,
            "tkw": tkw,
            "lc_on": lc_on,
            "lc_lengths": lc_lengths,
            "needles_n": needles_n,
            "ag_on": ag_on,
            "probes": probes,
            "loaded_envs": loaded_envs,
        },
    }
    state: dict[str, Any] = {
        "saved_rows": [],
        "nll_ref": 0.0,
        "ref_seqs": [],
        "ref_texts": [],
        "ref_eos": [],
        "q_seqs": [],
        "q_texts": [],
        "q_eos": [],
        "ref_lc": None,
        "q_lc": None,
        "cases": cases,
        "ref_probes": [],
        "ref_envs": {},
        "q_probes": [],
        "q_envs": {},
        "gen_tps": None,
        "prompt_tps": None,
        "rotated": None,
        "obs_kv": None,
        "kld_s": 0.0,
        "nll_q": 0.0,
        "prefill_s": 0.0,
        "top1": 0,
        "total_tok": 0,
        "prefill_t": 0,
        "in_vllm": in_vllm,
        "q_in_vllm": q_in_vllm,
        "use_vllm_srv": cand_vllm_srv,
        "srv_ctx": srv_ctx,
    }
    with tempfile.TemporaryDirectory(
        prefix=".actuator-judge-", dir=out, ignore_cleanup_errors=True
    ) as ws:
        work = Path(ws)
        if run_kld:
            _s._preflight_logit_cache_disk(
                work,
                total_tokens=sum(len(ids) - 1 for _, ids in tok_rows),
                vocab_size=_s._vocab_size_for_model(ref_path, tokenizer),
            )
        _run_torch_vllm_reference_pass(ref_path, out, work, ctx=pass_ctx, state=state)
        _run_torch_vllm_quantized_pass(q_path, ref_path, out, work, ctx=pass_ctx, state=state)
    return _assemble_torch_vllm_doc(q_path, ref_path, out, runtime=runtime, opts=opts, state=state)


def _assemble_torch_vllm_doc(
    q_path: Path,
    ref_path: Path,
    out: Path,
    *,
    runtime: str,
    opts: Mapping[str, Any],
    state: Mapping[str, Any],
) -> dict[str, Any]:
    run_kld = bool(opts["run_kld"])
    lc_on = bool(opts["long_context"])
    ag_on = bool(opts["agent_eval"])
    kv_str = opts.get("kv_str")
    adapter_p = opts.get("adapter_path")
    adapter_rank = opts.get("adapter_rank")
    vllm_url = opts.get("vllm_base_url")
    eval_ctx = int(opts["eval_ctx"])
    req_ctx = int(opts["context"])
    rtok = int(opts["rollout_tokens"])
    speed = bool(opts["speed"])
    lc_lengths = opts.get("lc_lengths")
    ag_envs = opts.get("ag_envs")
    entry: dict[str, Any] = {
        "file": q_path.name,
        "artifact": _m._identity(q_path, format_name=runtime),
        "type": _m._detect_hf_quant_type(q_path, runtime),
    }
    if run_kld:
        total_tok = int(state["total_tok"])
        if total_tok <= 0:
            raise ActuatorRefusal(f"{_m._NOT_COMPARED}: zero tokens scored.", code="runtime_failed")
        km = max(0.0, float(state["kld_s"]) / total_tok)
        dppl = math.exp(min(float(state["nll_q"]) / total_tok, 80.0)) - math.exp(
            min(float(state["nll_ref"]) / total_tok, 80.0)
        )
        entry.update(
            {
                "kld_mean": km,
                "delta_ppl": dppl,
                "top_token_agreement": int(state["top1"]) / total_tok,
                "rows": len(state["saved_rows"]),
                "tokens_scored": total_tok,
                "divergence_at_32": _m.compute_rollout_divergence(
                    state["ref_seqs"], state["q_seqs"], rollout_tokens=rtok
                ),
                "sanity": _m.evaluate_rollout_sanity(
                    state["ref_texts"],
                    state["q_texts"],
                    eos_ref=state["ref_eos"],
                    eos_quant=state["q_eos"],
                    rollout_tokens=rtok,
                ),
                "kld_engine": "transformers",
                "rollout_engine": "vllm"
                if (state["in_vllm"] or state["use_vllm_srv"])
                else "transformers",
            }
        )
        if speed:
            pf_s = float(state["prefill_s"])
            pf_t = int(state["prefill_t"])
            entry["prompt_tokens_per_second"] = (
                state["prompt_tps"]
                if state["q_in_vllm"]
                else (float(pf_t / pf_s) if (runtime != "vllm" and pf_s > 0 and pf_t > 0) else None)
            )
            entry["generated_tokens_per_second"] = (
                state["gen_tps"] if (state["q_in_vllm"] or runtime != "vllm") else None
            )
        if state["rotated"]:
            entry["notes"] = [state["rotated"]]
    doc: dict[str, Any] = {
        "schema": _m.SCHEMA,
        "runtime": runtime,
        "run": opts.get("run_name"),
        "reference": {
            "model": ref_path.name,
            "made": f"16-bit reference ({ref_path.name})",
            "artifact": _m._identity(ref_path, format_name="backend-native"),
        },
        "reference_logit_cache_dtype": "float16",
        "rows": len(state["saved_rows"]),
        "context": eval_ctx,
        "eval_context": eval_ctx,
        "files": [entry],
    }
    if req_ctx != eval_ctx:
        doc["requested_context"] = req_ctx
    eff_kv = (
        state["obs_kv"]
        if (runtime == "torchao" and state["obs_kv"] is not None)
        else (kv_str if (runtime != "vllm" or state["in_vllm"] or state["use_vllm_srv"]) else None)
    )
    if eff_kv is not None:
        doc["kv_quant"] = eff_kv
    if opts.get("allocation") is not None:
        doc["allocation"] = dict(opts["allocation"])
    if opts.get("adapter_info") is not None:
        doc["adapter"] = dict(opts["adapter_info"])
    if lc_on and state["cases"] is not None and state["q_lc"] is not None and lc_lengths:
        flags = (
            (
                [f"vllm-openai:{vllm_url}"]
                if vllm_url
                else _s.build_vllm_server_argv(
                    q_path.name,
                    port=0,
                    max_model_len=int(state["srv_ctx"]),
                    kv_quant=kv_str or "auto",
                    python_exe="python",
                    adapter_path=adapter_p,
                    max_lora_rank=adapter_rank,
                )
            )
            if runtime == "vllm"
            else [
                "transformers.generate",
                f"--max-context={lc_lengths[-1]}",
                f"--kv-dtype={eff_kv or 'bf16'}",
            ]
        )
        entry["long_context_recall"] = doc["long_context_recall"] = (
            _m.summarize_long_context_results(
                runtime=runtime,
                kv_quant=eff_kv,
                cpu_moe=None,
                serving_flags=flags,
                cases=state["cases"],
                quant_outcomes=state["q_lc"],
                ref_outcomes=state["ref_lc"],
            )
        )
    if ag_on and ag_envs is not None:
        if not state["ref_probes"] or not state["q_probes"]:
            raise ActuatorRefusal(
                (
                    f"{_m._NOT_COMPARED}: paired agent evaluation requires both reference and "
                    "candidate outputs."
                ),
                code="runtime_failed",
            )
        entry["agent_verdict"] = doc["agent_verdict"] = _m._assemble_agent_verdict(
            runtime,
            eff_kv,
            None,
            ag_envs,
            state["ref_probes"],
            state["q_probes"],
            state["ref_envs"],
            state["q_envs"],
        )
    _m._write_quantized_json(out, doc)
    return doc


def _judge_mlx(
    q_path: Path, ref_path: Path, out: Path, *, opts: Mapping[str, Any]
) -> dict[str, Any]:
    """Unified <=2-load MLX evaluator (1 reference child load + 1 quantized child load)."""
    from actuator.adapters.mlx.eval import judge_quantized_mlx

    eval_ctx = int(opts["eval_ctx"])
    req_ctx = int(opts["context"])
    kv_bits = int(opts["norm_kv"]) if opts.get("norm_kv") is not None else None
    run_kld = bool(opts["run_kld"])
    lc_on = bool(opts["long_context"])
    ag_on = bool(opts["agent_eval"])
    kld_texts = (
        [t for t in (opts.get("row_texts") or ()) if t.strip()][
            : max(1, int(opts.get("max_kld_rows", 32)))
        ]
        if run_kld
        else []
    )
    active_p = (
        [p for p in (opts.get("prompts") or ()) if (p.strip() if isinstance(p, str) else bool(p))][
            : max(1, int(opts.get("max_rollout_prompts", 16)))
        ]
        if run_kld
        else []
    )
    tkw = (
        {"enable_thinking": th}
        if (
            any(not isinstance(p, str) for p in active_p)
            and (th := _m._rollout_thinking(ref_path, opts.get("row_objs") or ())) is not None
        )
        else None
    )
    lc_lengths = opts.get("lc_lengths")
    cases = (
        _m.generate_needle_cases(
            lc_lengths,
            needles_per_length=int(opts.get("needles_per_length", _m.DEFAULT_NEEDLES_PER_LENGTH)),
            token_counter=(
                tc := _m._build_hf_token_counter(
                    (q_path, ref_path), template_kwargs={"enable_thinking": False}
                )
            )[0],
            message_token_counter=tc[1],
            max_context=lc_lengths[-1],
        )
        if (lc_on and lc_lengths)
        else None
    )
    ag_envs = opts.get("ag_envs")
    probes = (
        list(_m.TOOL_CALL_JSON_PROBES)[: opts.get("max_agent_tasks")]
        if (ag_on and opts.get("max_agent_tasks") is not None)
        else (list(_m.TOOL_CALL_JSON_PROBES) if ag_on else [])
    )

    res = judge_quantized_mlx(
        ref_path,
        q_path,
        kld_texts,
        active_p,
        max_tokens_per_row=eval_ctx,
        rollout_tokens=int(opts["rollout_tokens"]),
        kv_bits=kv_bits,
        speed=bool(opts["speed"]),
        template_kwargs=tkw,
        run_kld=run_kld,
        long_context_prompts=[[dict(m) for m in c.messages] for c in cases] if cases else None,
        agent_spec={
            "probes": probes,
            "env_names": list(ag_envs),
            "max_tasks_per_env": opts.get("max_agent_tasks"),
            "max_tokens": _m._AGENT_MAX_TOKENS,
        }
        if (ag_on and ag_envs)
        else None,
    )
    entry: dict[str, Any] = {
        "file": q_path.name,
        "artifact": _m._identity(q_path, format_name="mlx"),
        "type": res.get("type") or _m._detect_hf_quant_type(q_path, "mlx"),
    }
    if run_kld:
        entry.update(
            {
                k: res[k]
                for k in (
                    "divergence_at_32",
                    "kld_mean",
                    "delta_ppl",
                    "top_token_agreement",
                    "rows",
                    "tokens_scored",
                    "sanity",
                )
            }
        )
        if opts["speed"]:
            entry.update(
                {
                    "prompt_tokens_per_second": res.get("prompt_tokens_per_second"),
                    "generated_tokens_per_second": res.get("generated_tokens_per_second"),
                }
            )
    doc: dict[str, Any] = {
        "schema": _m.SCHEMA,
        "runtime": "mlx",
        "run": opts.get("run_name"),
        "reference": {
            "model": ref_path.name,
            "made": f"16-bit MLX/HF reference ({ref_path.name})",
            "artifact": _m._identity(ref_path, format_name="backend-native"),
        },
        "reference_logit_cache_dtype": "float16",
        "rows": int(res.get("rows") or 0),
        "context": eval_ctx,
        "eval_context": eval_ctx,
        "files": [entry],
    }
    if req_ctx != eval_ctx:
        doc["requested_context"] = req_ctx
    if kv_bits is not None:
        doc["kv_quant"] = kv_bits
    if opts.get("allocation") is not None:
        doc["allocation"] = dict(opts["allocation"])
    if cases and res.get("long_context_quant") is not None and lc_lengths:
        q_lc = [
            {
                "passed": _m.grade_passkey_reply(it["text"], c.passkey),
                "prompt_tok_s": it.get("prompt_tps"),
                "gen_tok_s": it.get("gen_tps"),
                "end_to_end_tok_s": it.get("end_to_end_tok_s"),
                "prompt_tokens": it.get("prompt_tokens"),
            }
            for c, it in zip(cases, res["long_context_quant"], strict=True)
        ]
        r_lc = (
            [
                {
                    "passed": _m.grade_passkey_reply(it["text"], c.passkey),
                    "prompt_tok_s": it.get("prompt_tps"),
                    "gen_tok_s": it.get("gen_tps"),
                    "end_to_end_tok_s": it.get("end_to_end_tok_s"),
                    "prompt_tokens": it.get("prompt_tokens"),
                }
                for c, it in zip(cases, res["long_context_ref"], strict=True)
            ]
            if res.get("long_context_ref") is not None
            else None
        )
        entry["long_context_recall"] = doc["long_context_recall"] = (
            _m.summarize_long_context_results(
                runtime="mlx",
                kv_quant=kv_bits,
                cpu_moe=None,
                serving_flags=[
                    "mlx_lm.stream_generate",
                    f"--max-context={lc_lengths[-1]}",
                    *(["--kv-bits", str(kv_bits)] if kv_bits is not None else []),
                ],
                cases=cases,
                quant_outcomes=q_lc,
                ref_outcomes=r_lc,
            )
        )
    if ag_on and ag_envs and res.get("agent_ref") and res.get("agent_quant"):
        entry["agent_verdict"] = doc["agent_verdict"] = _m._assemble_agent_verdict(
            "mlx",
            kv_bits,
            None,
            ag_envs,
            res["agent_ref"]["probe_outcomes"],
            res["agent_quant"]["probe_outcomes"],
            res["agent_ref"]["env_results"],
            res["agent_quant"]["env_results"],
        )
    _m._write_quantized_json(out, doc)
    return doc
