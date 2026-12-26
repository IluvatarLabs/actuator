"""Quantized artifact inspection, HF/MLX checkpoint evaluation, and ``judge_quantized`` entry points."""

from __future__ import annotations

import importlib.util
import json
import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.actuators.export import inspect_artifact
from actuator.audit.evidence import write_with_digest
from actuator.eval.heldout import row_text
from actuator.eval.judge import resolve_artifact
from actuator.eval.quantized._metrics import AGENT_MAX_TOKENS
from actuator.eval.quantized._request import (
    RUNTIMES,
    EvalRequest,
    Played,
    Workload,
    compare_rollouts,
    evaluation_rows,
    load_tokenizer,
)
from actuator.eval.quantized._sessions import (
    NO_THINKING,
    Reply,
    TokenScores,
    TorchSession,
    VllmSession,
    _model_weight_bytes,
    _preflight_logit_cache_disk,
    positive,
    prompt_ids,
    read_config,
    refuse,
    reply_speeds,
    require_packages,
    vllm_argv,
)
from actuator.recipes.traits import stored_as, text_config

SCHEMA = "actuator.quantized/v1"
QUANTIZED_FILE = "quantized.json"
_MOST_ROWS = 32
_VLLM_WORKSPACE = 5 << 30
_CUTLASS_INT8 = "CutlassInt8ScaledMMLinearKernel"


def identity(path: Path, format_name: str) -> dict[str, Any]:
    return {**inspect_artifact(path, format_name=format_name).as_dict(), "path": path.name}


def reference_model(path: Path) -> Path:
    return Path(resolve_artifact(str(path)))


def _read_json_refuse(
    file: Path, what: str = "", code: str | None = None, **facts: Any
) -> dict[str, Any]:
    try:
        doc = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise refuse(f"could not read {what or file}: {exc}", code, **facts) from exc
    if not isinstance(doc, Mapping):
        raise refuse(f"{what or file} must be a JSON object.", code, **facts)
    return dict(doc)


def detect_runtime(quantized_path: str | Path) -> str:
    path = Path(quantized_path).expanduser()
    if not path.exists():
        raise refuse(f"quantized artifact not found at {path}.")
    if path.is_file():
        if path.suffix.lower() == ".gguf":
            return "gguf"
        raise refuse(f"cannot detect runtime for {path.name}; expected .gguf or model directory.")
    if next(path.glob("*.gguf"), None):
        return "gguf"
    file = path / "config.json"
    config = _read_json_refuse(file) if file.is_file() else {}
    method = stored_as(config).method.replace("_", "-")
    made = config.get("quantization_config")
    made = made if isinstance(made, Mapping) else {}
    if method == "compressed-tensors" or "config_groups" in made:
        return "vllm"
    if method == "torchao" or "quant_type" in made:
        return "torchao"
    if method == "mlx":
        return "mlx"
    raise refuse(f"could not detect quantized runtime (gguf, mlx, vllm, or torchao) from {path}.")


def config_groups(model_dir: Path) -> list[Mapping[str, Any]]:
    groups = (read_config(model_dir).get("quantization_config") or {}).get("config_groups")
    return list(groups.values()) if isinstance(groups, Mapping) else []


def number_format(model_dir: Path, runtime: str) -> str:
    config = read_config(model_dir)
    made = config.get("quantization_config")
    if not isinstance(made, Mapping):
        text = text_config(config)
        return text.get("dtype") or text.get("torch_dtype") or runtime
    for group in config_groups(model_dir)[:1]:
        weights = group.get("weights") or {}
        inputs = (group.get("input_activations") or {}).get("num_bits")
        if weights.get("num_bits"):
            kind = f"{weights.get('type') or 'q'}{weights['num_bits']}"
            return f"{kind}a{inputs}" if inputs else kind
    kinds = made.get("quant_type")
    if isinstance(kinds, Mapping):
        parts = [kinds] if kinds.get("_type") else kinds.values()
        names = {str(p["_type"]) for p in parts if isinstance(p, Mapping) and "_type" in p}
        kinds = "+".join(sorted(names)) or kinds
    return str(kinds or made.get("quant_method") or runtime)


def inspect_adapter(folder: Path) -> dict[str, Any]:
    facts = {"adapter_path": str(folder)}
    file = folder / "adapter_config.json"
    if not file.is_file() or not next(folder.glob("*.safetensors"), None):
        raise refuse(
            f"invalid adapter directory {folder} (needs adapter_config.json and *.safetensors).",
            "compat_conflict",
            **facts,
        )
    rank = _read_json_refuse(file, code="compat_conflict", **facts).get("r", 64)
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
        raise refuse(
            f"{file} declares invalid rank r={rank!r}.",
            "compat_conflict",
            **facts,
            adapter_rank=rank,
        )
    return {
        "path": str(folder),
        "sha256": inspect_artifact(folder, format_name="adapter").digest,
        "rank": rank,
        **({"method": "eora"} if (folder / "eora_receipt.json").is_file() else {}),
    }


def write_document(folder: Path, document: Mapping[str, Any]) -> None:
    try:
        text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False)
    except ValueError as exc:
        raise refuse(
            f"quantized evaluation produced non-finite values ({exc}).",
            "runtime_failed",
            runtime=document["runtime"],
        ) from exc
    write_with_digest(folder / QUANTIZED_FILE, f"{text}\n".encode())


def _plan_vllm(request: EvalRequest) -> tuple[bool, bool, tuple[str, ...]]:
    if request.runtime != "vllm":
        return False, False, ()
    free = None
    if all(importlib.util.find_spec(n) for n in ("torch", "vllm")):
        import torch

        if torch.cuda.is_available():
            try:
                free = torch.cuda.mem_get_info()[0]
            except RuntimeError as exc:
                raise refuse(
                    f"the GPU has no memory left to start on: {exc}", "out_of_memory"
                ) from exc
    times = False
    answers = False
    without: tuple[str, ...] = ()
    if free is not None:
        served = request.long_context or request.agent_eval
        times = served or (_model_weight_bytes(request.files[0]) + _VLLM_WORKSPACE <= free)
        answers = times and (
            served or (_model_weight_bytes(request.reference) + _VLLM_WORKSPACE <= free)
        )
        inputs = [g.get("input_activations") or {} for g in config_groups(request.files[0])]
        int8 = any((i.get("type"), i.get("num_bits")) == ("int", 8) for i in inputs)
        without = (_CUTLASS_INT8,) if torch.cuda.get_device_capability()[0] >= 10 and int8 else ()
    if request.kv_quant == "fp8" and not answers:
        raise refuse(
            f"--kv-quant fp8 requires vLLM on CUDA with room for both models (free {(free or 0) / (1 << 30):.1f} GiB).",
            "hardware_unsupported" if free is None else "out_of_memory",
        )
    return times, answers, without


def _prepare_workload(request: EvalRequest) -> tuple[Path, Any, Workload, list[str]]:
    quantized = request.files[0]
    rows = evaluation_rows(request) if request.run_kld else []
    tokenizer = load_tokenizer(request.reference, quantized)
    load = Workload(request, rows, tokenizer)
    needle_tok = load_tokenizer(quantized, request.reference)
    if needle_tok is None:
        load.hide_needles(None)
    else:
        load.hide_needles(
            lambda text: len(needle_tok.encode(text, add_special_tokens=False)),
            lambda msgs: len(prompt_ids(needle_tok, msgs, NO_THINKING)),
        )
    return quantized, tokenizer, load, [t for t in map(row_text, rows) if t.strip()][:_MOST_ROWS]


def _reference_doc(request: EvalRequest, kind: str = "") -> dict[str, Any]:
    return {
        "model": request.reference.name,
        "made": f"16-bit {kind}reference ({request.reference.name})",
        "artifact": identity(request.reference, "backend-native"),
    }


def judge_checkpoint(request: EvalRequest) -> dict[str, Any]:
    original = request.reference
    adapter = None if request.adapter_path is None else inspect_adapter(request.adapter_path)
    lora = adapter and (request.adapter_path, adapter["rank"])
    times, answers, without = _plan_vllm(request)
    if request.run_kld or not answers:
        require_packages(request.runtime)
    quantized, tokenizer, load, texts = _prepare_workload(request)
    scored: list[list[int]] = []
    if request.run_kld:
        for t in texts:
            ids = list(
                tokenizer(t, truncation=True, max_length=request.scored_context)["input_ids"]
            )
            if len(ids) > 1:
                scored.append(ids)
    if request.run_kld and not scored:
        raise refuse("evaluation rows held fewer than 2 tokens each.")
    context = max(
        4096,
        *request.long_context_lengths,
        request.context if request.agent_eval else 0,
        request.scored_context + request.rollout_tokens + 64,
    )
    before = Played()
    after = Played()
    ref_nll = 0.0
    scores = TokenScores()
    kv_dtype = request.kv_quant if request.runtime == "torchao" else None
    rotations = None
    speeds: dict[str, float | None] = {}
    with tempfile.TemporaryDirectory(
        prefix=".actuator-judge-", dir=request.out_dir, ignore_cleanup_errors=True
    ) as folder:
        work = Path(folder)

        def serve(model: Path, log: str, **opts: Any) -> VllmSession:
            return VllmSession(
                model,
                tokenizer=tokenizer,
                context=context,
                folder=work,
                log=request.out_dir / log,
                **opts,
            )

        if scored:
            vocab = text_config(read_config(original)).get("vocab_size") or len(tokenizer)
            _preflight_logit_cache_disk(
                work, total_tokens=sum(len(ids) - 1 for ids in scored), vocab_size=vocab
            )
        if scored or not answers:
            with TorchSession(original, tokenizer=tokenizer) as session:
                ref_nll = sum(
                    session.save_logits(ids, work / f"{i}.pt") for i, ids in enumerate(scored)
                )
                if not answers:
                    before = load.play(session)
        if answers:
            with serve(original, "vllm-ref.log") as session:
                before = load.play(session)
        if scored or not answers:
            with TorchSession(
                quantized,
                tokenizer=tokenizer,
                runtime=request.runtime,
                kv_dtype=kv_dtype,
                adapter=request.adapter_path,
            ) as session:
                rotations = session.rotations
                kv_dtype = session.kv_dtype
                for i, ids in enumerate(scored):
                    scores += session.score_against(ids, work / f"{i}.pt")
                if not answers:
                    after = load.play(session)
                    speeds = reply_speeds(after.rollouts, scores=scores)
        if answers or (times and request.speed and load.prompts):
            with serve(
                quantized,
                "vllm-quantized.log",
                kv_quant=request.kv_quant,
                adapter=lora,
                without_kernels=without,
            ) as session:
                if answers:
                    after = load.play(session, timed=request.speed)
                    speeds = reply_speeds(after.rollouts)
                else:
                    speeds = reply_speeds(load.roll(session, timed=True))

    on_vllm = request.runtime == "vllm"
    entry: dict[str, Any] = {
        "file": quantized.name,
        "artifact": identity(quantized, request.runtime),
        "type": number_format(quantized, request.runtime),
    }
    if scored:
        drift = {
            "kld_mean": scores.kld / scores.tokens,
            "delta_ppl": math.exp(min(scores.nll / scores.tokens, 80.0))
            - math.exp(min(ref_nll / scores.tokens, 80.0)),
            "top_token_agreement": scores.same_top / scores.tokens,
        }
        if not all(map(math.isfinite, drift.values())):
            raise refuse("non-finite KLD metrics.", "runtime_failed")
        entry |= {
            **drift,
            "kld_mean": max(0.0, drift["kld_mean"]),
            "rows": len(scored),
            "tokens_scored": scores.tokens,
            "kld_engine": "transformers",
            "rollout_engine": "vllm" if answers else "transformers",
            **compare_rollouts(before.rollouts, after.rollouts, request.rollout_tokens),
        }
        if request.speed:
            entry |= speeds if (not on_vllm or times) else dict.fromkeys(speeds)
        if rotations:
            entry["notes"] = [rotations]
    kv_quant = request.kv_quant if (on_vllm and answers) else (None if on_vllm else kv_dtype)
    flags = ["transformers.generate"] + ([] if on_vllm else [f"--kv-dtype={kv_dtype}"])
    if request.long_context:
        flags = (
            vllm_argv(
                quantized.name, port=0, context=context, kv_quant=request.kv_quant, adapter=lora
            )
            if answers
            else [flags[0], f"--max-context={request.long_context_lengths[-1]}", *flags[1:]]
        )
    entry |= load.compare_served(before, after, kv_quant=kv_quant, serving_flags=flags)
    return {
        "reference": _reference_doc(request),
        "rows": len(scored),
        "files": [entry],
        "kv_quant": kv_quant,
        "adapter": adapter,
        "reference_logit_cache_dtype": "float16",
    }


def judge_mlx(request: EvalRequest) -> dict[str, Any]:
    from actuator.adapters.mlx.eval import judge_quantized_mlx

    quantized, _, load, texts = _prepare_workload(request)
    passes: dict[str, Any] = {"run_kld": request.run_kld}
    if load.needles:
        passes["long_context_prompts"] = [list(c.messages) for c in load.needles]
    if request.agent_eval:
        passes["agent_spec"] = {
            "probes": load.tool_probes,
            "env_names": list(request.agent_envs),
            "max_tasks_per_env": request.max_agent_tasks,
            "max_tokens": AGENT_MAX_TOKENS,
        }
    found = judge_quantized_mlx(
        request.reference,
        quantized,
        texts,
        load.prompts,
        max_tokens_per_row=request.scored_context,
        rollout_tokens=request.rollout_tokens,
        kv_bits=request.kv_quant,
        speed=request.speed,
        template_kwargs=load.template_kwargs,
        **passes,
    )
    entry: dict[str, Any] = {
        "file": quantized.name,
        "artifact": identity(quantized, "mlx"),
        "type": found.get("type") or number_format(quantized, "mlx"),
    }
    if request.run_kld:
        keys = [
            "kld_mean",
            "delta_ppl",
            "top_token_agreement",
            "tokens_scored",
            "rows",
            "divergence_at_32",
            "sanity",
        ]
        if request.speed:
            keys += ["prompt_tokens_per_second", "generated_tokens_per_second"]
        entry |= {k: found.get(k) for k in keys}

    def side(name: str) -> Played:
        agent = found.get(f"agent_{name}")
        replies = []
        for a in found.get(f"long_context_{name}") or ():
            s = positive(a["end_to_end_tok_s"])
            replies.append(
                Reply(
                    a["text"],
                    (a["prompt_tokens"] + a["completion_tokens"]) / s if s else 0.0,
                    prompt_tokens=a["prompt_tokens"],
                    completion_tokens=a["completion_tokens"],
                    prompt_tok_s=a["prompt_tps"],
                    gen_tok_s=a["gen_tps"],
                )
            )
        return Played([], replies, agent and (agent["probe_outcomes"], agent["env_results"]))

    flags = ["mlx_lm.stream_generate"]
    if request.long_context:
        flags.append(f"--max-context={request.long_context_lengths[-1]}")
    if request.kv_quant is not None:
        flags += ["--kv-bits", str(request.kv_quant)]
    entry |= load.compare_served(
        side("ref"), side("quant"), kv_quant=request.kv_quant, serving_flags=flags
    )
    return {
        "reference": _reference_doc(request, "MLX/HF "),
        "rows": int(found.get("rows") or 0),
        "files": [entry],
        "kv_quant": request.kv_quant,
        "reference_logit_cache_dtype": "float16",
    }


def judge_quantized(request: EvalRequest) -> dict[str, Any]:
    from actuator.eval.quantized._backend_gguf import judge_gguf

    runners = {
        "gguf": judge_gguf,
        "mlx": judge_mlx,
        "vllm": judge_checkpoint,
        "torchao": judge_checkpoint,
    }
    ctx = request.scored_context
    doc = {
        "schema": SCHEMA,
        "runtime": request.runtime,
        "run": request.run_name,
        "context": ctx,
        "eval_context": ctx,
        "requested_context": request.context if request.context != ctx else None,
        "allocation": request.allocation,
        **runners[request.runtime](request),
    }
    if len(doc["files"]) == 1:
        for name in ("long_context_recall", "agent_verdict"):
            doc[name] = doc["files"][0].get(name)
    doc = {k: v for k, v in doc.items() if v is not None or k == "run"}
    write_document(request.out_dir, doc)
    return doc


def judge_export(
    run_dir: str | Path | None, files: Sequence[str | Path], **options: Any
) -> dict[str, Any]:
    quantized = [Path(file).absolute() for file in files]
    if not quantized:
        raise refuse("no file was given.")
    model = options.pop("reference_model", None)
    if model is not None:
        model = reference_model(Path(model).expanduser().absolute())
    elif run_dir is not None:
        run = Path(run_dir).absolute()
        kept = reference_model(run)
        model = kept if kept != run else run / "export-native"
    elif options.get("base") is None:
        raise refuse("pass base, reference_model, or run_dir.")
    out = Path(options.pop("out_dir", None) or quantized[0].parent).absolute()
    return judge_quantized(
        EvalRequest.of(
            "gguf",
            quantized,
            out,
            **{"rollout_check": False, **options, "reference": model, "run_dir": run_dir},
        )
    )


def _trimmed_vocabulary(folder: Path) -> dict[str, Any]:
    file = folder / "vocab_trim_meta.json"
    if not file.is_file():
        return {}
    trim = _read_json_refuse(file, file.name)
    kept = trim.pop("kept_token_ids", None)
    return {"vocab_trim": trim, "kept_token_ids": kept}


def judge_artifact(
    quantized_path: str | Path,
    *,
    reference_path: str | Path,
    out_dir: str | Path,
    runtime: str = "auto",
    **options: Any,
) -> dict[str, Any]:
    given, original = (Path(p).expanduser().absolute() for p in (quantized_path, reference_path))
    if not given.exists() or not original.exists():
        raise refuse(f"quantized or reference artifact not found ({given}, {original}).")
    original = reference_model(original)
    runtime = str(runtime).strip().lower()
    runtime = detect_runtime(given) if runtime == "auto" else runtime
    if runtime not in RUNTIMES:
        raise refuse(f"unknown runtime {runtime!r}; expected auto or {', '.join(RUNTIMES)}.")
    if options.get("adapter_path") is not None and runtime != "vllm":
        raise refuse(
            "PEFT/EoRA adapter evaluation is supported only for runtime='vllm'.", "compat_conflict"
        )
    options = {k: v for k, v in options.items() if v is not None}
    options["reference"] = original
    files = [given]
    if runtime == "gguf":
        files = [given] if given.is_file() else sorted(given.glob("*.gguf"))
        if not files:
            raise refuse(f"no .gguf files found in {given}.")
        options = {**_trimmed_vocabulary(files[0].parent), **options}
        if original.is_file() and original.suffix.lower() == ".gguf":
            options["base"] = options.pop("reference")
    return judge_quantized(
        EvalRequest.of(runtime, files, Path(out_dir).expanduser().absolute(), **options)
    )
