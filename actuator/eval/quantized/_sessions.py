"""A model opened for evaluation in this process, on vLLM or on llama.cpp's server."""

from __future__ import annotations

import gc
import http.client
import importlib.util
import json
import math
import os
import shlex
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, install_command
from actuator.eval.providers import content_text
from actuator.io.atomic import read_json
from actuator.modeling.probes import render_chat
from actuator.net.http import LoopbackHTTPClient
from actuator.recipes.traits import text_config
from actuator.runtime import llama_server, vllm_server

NOT_COMPARED = "The comparison with the full-size model did not run"
NO_THINKING = {"enable_thinking": False}
VLLM_ADAPTER = "eora"
_REQUEST_TIMEOUT = 1800.0
_GIB = 1 << 30
_MIB = 1 << 20
_DTYPES = {"bfloat16": "bf16", "float16": "f16", "half": "f16", "float32": "f32", "float": "f32"}
Messages = Sequence[Mapping[str, Any]]
Prompt = str | Messages


def refuse(message: str, code: str | None = None, **facts: Any) -> ActuatorRefusal:
    return ActuatorRefusal(f"{NOT_COMPARED}: {message}", code=code, facts=facts)


def positive(value: Any) -> float | None:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    return float(value) if ok and math.isfinite(value) and value > 0 else None


@dataclass(frozen=True)
class Ask:
    prompt: Prompt
    max_tokens: int
    template_kwargs: Mapping[str, Any] | None = None
    timed: bool = False


@dataclass(frozen=True)
class Reply:
    text: str
    seconds: float = 0.0
    tokens: list[int] = field(default_factory=list)
    stopped: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prompt_tok_s: float | None = None
    gen_tok_s: float | None = None

    @property
    def end_to_end_tok_s(self) -> float | None:
        total = (self.prompt_tokens or 0) + (self.completion_tokens or 0)
        return total / self.seconds if total and self.seconds > 0 else None


@dataclass(frozen=True)
class TokenScores:
    kld: float = 0.0
    nll: float = 0.0
    same_top: int = 0
    tokens: int = 0
    seconds: float = 0.0

    def __add__(self, other: TokenScores) -> TokenScores:
        return TokenScores(*map(sum, zip(astuple(self), astuple(other))))


def reply_speeds(
    replies: Sequence[Reply], *, weighted: bool = False, scores: TokenScores | None = None
) -> dict[str, Any]:
    if scores is not None:
        secs = math.fsum(r.seconds for r in replies)
        toks = sum(r.completion_tokens or 0 for r in replies)
        p_tps = scores.tokens / scores.seconds if scores.seconds > 0 else None
        g_tps = toks / secs if toks and secs > 0 else None
        return {"prompt_tokens_per_second": p_tps, "generated_tokens_per_second": g_tps}
    out: dict[str, Any] = {}
    for kind, short, label in (("prompt", "prompt", "prompt"), ("completion", "gen", "generated")):
        if weighted:
            known = []
            for r in replies:
                c = getattr(r, f"{kind}_tokens")
                s = getattr(r, f"{short}_tok_s")
                if c and s:
                    known.append((c, s))
            toks = sum(c for c, _ in known)
            out[f"{label}_tokens"] = toks
            tps = toks / math.fsum(c / s for c, s in known) if known else None
        else:
            vals = []
            for r in replies:
                v = getattr(r, f"{short}_tok_s")
                if v is not None:
                    vals.append(v)
            tps = math.fsum(vals) / len(vals) if vals else None
        out[f"{label}_tokens_per_second"] = tps
    return out


class EvalSession:
    def __enter__(self) -> EvalSession:
        try:
            self.open()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def complete(self, asked: Ask) -> Reply:
        return self.ask(asked)


def prompt_ids(
    tokenizer: Any, prompt: Prompt, template_kwargs: Mapping[str, Any] | None = None
) -> list[int]:
    if isinstance(prompt, str):
        return list(tokenizer(prompt)["input_ids"])
    return render_chat(tokenizer, prompt, tokenize=True, template_kwargs=template_kwargs)


def read_config(model_path: Path) -> Mapping[str, Any]:
    return read_json(model_path / "config.json") or {}


def _model_weight_bytes(model_path: Path) -> int:
    if not model_path.is_dir():
        return 0
    files = list(model_path.glob("*.safetensors")) or list(model_path.glob("*.bin"))
    return sum(f.stat().st_size for f in files if f.is_file())


@cache
def _vllm_supports_kv_cache_memory_bytes() -> bool:
    if importlib.util.find_spec("vllm") is None:
        return True
    mods = ("vllm.engine.arg_utils", "vllm.config.cache")
    for s in (importlib.util.find_spec(m) for m in mods):
        if s and s.origin and Path(s.origin).is_file():
            if "kv_cache_memory_bytes" in Path(s.origin).read_text(errors="ignore"):
                return True
    return False


def estimate_kv_cache_bytes(
    model_path: Path, *, context: int, kv_quant: str | None = None, concurrency: int = 2
) -> int:
    """Estimate bounded vLLM KV cache bytes needed for ``context`` tokens at ``concurrency``."""
    from actuator.recipes.hardware import vram_limit_gib

    t = text_config(read_config(model_path))
    layers = int(t.get("num_hidden_layers") or t.get("n_layer") or 32)
    heads = max(1, int(t.get("num_attention_heads") or t.get("n_head") or 16))
    kv_h = max(1, int(t.get("num_key_value_heads") or t.get("num_kv_heads") or heads))
    hdim = int(t.get("head_dim") or max(64, int(t.get("hidden_size") or 2048) // heads))
    elem = 1 if str(kv_quant or "").lower() == "fp8" else 2
    mla = t.get("kv_lora_rank")
    row = (int(mla) + int(t.get("qk_rope_head_dim") or 0)) if mla else 2 * kv_h * hdim
    lt = str(t.get("layer_types") or "").lower()
    hyb = bool(t.get("mamba_d_state")) or "linear" in lt or "mamba" in lt
    raw = int(layers * row * elem * max(512, int(context)) * max(1, concurrency) * 1.25)
    kv = max(256 * _MIB, raw + 256 * _MIB * hyb)
    limit = vram_limit_gib()
    if limit is not None:
        room = int(limit * _GIB) - _model_weight_bytes(model_path) - _GIB
        if room > 0:
            kv = min(kv, max(128 * _MIB, room))
    return kv


def not_installed(said: str, extra: str, **facts: Any) -> ActuatorRefusal:
    cmd = install_command(extra)
    return ActuatorRefusal(
        f"{said}: {cmd}", code="engine_missing", facts=facts, remedies=({"command": cmd},)
    )


def require_packages(runtime: str) -> None:
    missing = [n for n in ("torch", "transformers") if importlib.util.find_spec(n) is None]
    extra = "cuda" if runtime == "torchao" else "trl"
    said = f"{runtime} evaluation needs {', '.join(missing)}"
    extras = {
        "torchao": (("torchao",), "TorchAO evaluation needs torchao", "cuda"),
        "vllm": (
            ("vllm", "compressed_tensors"),
            "vLLM evaluation needs compressed-tensors or vLLM",
            "vllm",
        ),
    }
    if not missing and runtime in extras:
        pkgs, msg, ext = extras[runtime]
        if all(importlib.util.find_spec(n) is None for n in pkgs):
            missing = list(pkgs)
            said = msg
            extra = ext
    if missing:
        raise not_installed(f"{NOT_COMPARED}: {said}", extra, runtime=runtime, missing=missing)


def dtype_name(dtype: Any) -> str:
    name = str(dtype or "unknown").strip().lower().removeprefix("torch.")
    return _DTYPES.get(name, name)


def _attach_input_rotations(model: Any, model_path: Path) -> str | None:
    transforms = (read_config(model_path).get("quantization_config") or {}).get("transform_config")
    if not isinstance(transforms, Mapping) or not transforms.get("config_groups"):
        return None
    try:
        from compressed_tensors.transform import TransformConfig, apply_transform_config
    except ImportError as exc:
        raise not_installed(
            f"{NOT_COMPARED}: {model_path.name} uses online input rotations ({exc})",
            "vllm",
            missing=["compressed_tensors.transform"],
        ) from exc
    from safetensors import safe_open

    config = TransformConfig.model_validate(dict(transforms))
    attached: set[str] = set()
    for group, scheme in config.config_groups.items():
        scheme.apply = [a for a in scheme.apply if a.is_online()]
        attached.update(f"{group}_{getattr(a.location, 'value', a.location)}" for a in scheme.apply)
    if not attached:
        return None
    apply_transform_config(model, config)
    state = model.state_dict()
    for file in sorted(model_path.glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as stored:
            for key in stored.keys():
                parts = key.split(".")
                if key in state and len(parts) >= 2 and parts[-2] in attached:
                    state[key].copy_(stored.get_tensor(key).to(state[key].dtype))
    return f"{model_path.name} rotates inputs online ({', '.join(sorted(attached))}); attached via compressed-tensors"


def _attach_adapter(model: Any, adapter: Path) -> None:
    packed = [
        m
        for m in model.modules()
        if getattr(m, "weight_packed", None) is not None and getattr(m, "weight", None) is None
    ]
    for m in packed:
        m.weight = m.weight_packed
    try:
        from actuator.adapters.loading import attach_adapter

        attach_adapter(model, str(adapter), strict_adapter_check="error")
    except (AttributeError, RuntimeError, ValueError) as exc:
        raise refuse(f"could not attach adapter at {adapter}: {exc}", "compat_conflict") from exc
    for m in packed:
        del m.weight


class TorchSession(EvalSession):
    def __init__(
        self,
        model_path: Path,
        *,
        tokenizer: Any,
        runtime: str = "hf",
        kv_dtype: str | None = None,
        adapter: Path | None = None,
    ) -> None:
        self.model_path = model_path
        self.tokenizer = tokenizer
        self.runtime = runtime
        self.kv_dtype = kv_dtype
        self.adapter = adapter
        self.rotations: str | None = None
        self._model: Any = None
        self._stops: set[int] = set()
        self._cuda = False

    def open(self) -> None:
        import torch

        from actuator.adapters.loading import LoadSpec, load

        self._cuda = torch.cuda.is_available()
        loaded = load(
            LoadSpec(str(self.model_path), options={"device_map": "auto"} if self._cuda else {}),
            tokenizer=self.tokenizer,
        )
        self._model = loaded.model
        self._stops = {*loaded.eos_ids, self.tokenizer.eos_token_id} - {None}
        native = dtype_name(self._model.dtype)
        if self.kv_dtype not in (None, native):
            raise ActuatorRefusal(
                f"TorchAO uses native KV-cache dtype ({native}), so --kv-quant {self.kv_dtype!r} cannot apply.",
                code="compat_conflict",
                facts={"requested_kv_quant": self.kv_dtype, "observed_kv_dtype": native},
            )
        self.kv_dtype = native
        if self.runtime == "vllm":
            self.rotations = _attach_input_rotations(self._model, self.model_path)
        if self.adapter is not None:
            if importlib.util.find_spec("peft") is None:
                raise not_installed(
                    f"{NOT_COMPARED}: adapter evaluation requires peft", "trl", missing=["peft"]
                )
            _attach_adapter(self._model, self.adapter)

    def close(self) -> None:
        self._model = None
        if self._cuda:
            import torch

            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def _now(self) -> float:
        if self._cuda:
            import torch

            torch.cuda.synchronize()
        return time.perf_counter()

    def _logits(self, ids: Sequence[int], what: str) -> tuple[Any, Any, float]:
        import torch

        row = torch.tensor([ids], device=self._model.device)
        started = self._now()
        with torch.inference_mode():
            logits = self._model(input_ids=row[:, :-1]).logits[0].float()
        seconds = self._now() - started
        if not torch.isfinite(logits).all():
            raise refuse(f"non-finite {what} logits.", "runtime_failed")
        return logits, row[0, 1:, None].to(logits.device), seconds

    def save_logits(self, ids: Sequence[int], file: Path) -> float:
        import torch

        logits, targets, _ = self._logits(ids, "reference")
        with torch.inference_mode():
            torch.save((logits - logits.amax(dim=-1, keepdim=True)).to(torch.float16).cpu(), file)
            return -logits.log_softmax(dim=-1).gather(-1, targets).sum().item()

    def score_against(self, ids: Sequence[int], file: Path) -> TokenScores:
        import torch

        logits, targets, seconds = self._logits(ids, "quantized")
        with torch.inference_mode():
            ref = (
                torch.load(file, map_location=logits.device, weights_only=True)
                .float()
                .log_softmax(dim=-1)
            )
            own = logits.log_softmax(dim=-1)
            return TokenScores(
                (ref.exp() * (ref - own)).sum().item(),
                -own.gather(-1, targets).sum().item(),
                int((ref.argmax(-1) == own.argmax(-1)).sum().item()),
                len(targets),
                seconds,
            )

    def ask(self, asked: Ask) -> Reply:
        import torch

        ids = prompt_ids(self.tokenizer, asked.prompt, asked.template_kwargs)
        length = len(ids)
        tensor = torch.tensor([ids], device=self._model.device)
        pad = self.tokenizer.pad_token_id
        marks: list[float] = []
        streamer = type(
            "_T",
            (),
            {
                "put": staticmethod(lambda _t: marks.append(self._now())),
                "end": staticmethod(lambda: None),
            },
        )()
        started = self._now()
        with torch.inference_mode():
            generated = self._model.generate(
                tensor,
                attention_mask=torch.ones_like(tensor),
                max_new_tokens=asked.max_tokens,
                do_sample=False,
                pad_token_id=pad if pad is not None else next(iter(self._stops), None),
                streamer=streamer if asked.timed else None,
            )
        ended = self._now()
        new = generated[0, length:].tolist()
        end = next((i for i, t in enumerate(new) if t in self._stops), len(new))
        first = marks[1] if len(marks) >= 2 else None
        reading = None if first is None else first - started
        writing = None if first is None else ended - first
        return Reply(
            self.tokenizer.decode(new[:end], skip_special_tokens=True),
            ended - started,
            new[:end],
            end < len(new),
            length,
            len(new),
            length / reading if reading else None,
            (len(new) - 1) / writing if writing and len(new) > 1 else None,
        )


def _laid_out(asked: Ask) -> dict[str, Any]:
    return {
        "messages": [dict(t) for t in asked.prompt],
        **({"chat_template_kwargs": dict(asked.template_kwargs)} if asked.template_kwargs else {}),
    }


class _ServedSession(EvalSession):
    runtime = ""
    greedy: Mapping[str, Any] = {}
    patience = 900.0

    def __init__(self, model_path: Path, folder: Path, log: Path) -> None:
        self.model_path = model_path
        self.folder = folder
        self.log = log
        self.port = vllm_server.find_free_local_port()
        self.argv: list[str] = []
        self.env: dict[str, str] = {}
        self._handle: Any = None
        self._client: LoopbackHTTPClient | None = None

    def open(self) -> None:
        self._handle = self._start(
            self.argv, port=self.port, env=self.env, cwd=self.folder, log_path=self.log
        )
        try:
            self._wait(self._handle, timeout_s=self.patience, poll_interval_s=0.2)
        except vllm_server.NoRoom as exc:
            facts = {
                "runtime": self.runtime,
                "model": self.model_path.name,
                "log": str(self.log),
                **dict(getattr(exc, "facts", {}) or {}),
            }
            raise ActuatorRefusal(
                f"{NOT_COMPARED}: GPU has too little free VRAM for vLLM to serve "
                f"{self.model_path.name} (check `nvidia-smi`). Lower `--context` "
                "(or `context:` on `eval_quantized`), set `ACTUATOR_VRAM_LIMIT_GB`, "
                "close other GPU workloads, or evaluate a smaller model.",
                code="out_of_memory",
                facts=facts,
            ) from None
        except (RuntimeError, TimeoutError) as exc:
            msg = f"{NOT_COMPARED}: {self.runtime} server failed to start for {self.model_path.name}: {exc}"
            raise self._fail(msg, log=str(self.log)) from exc
        self._client = LoopbackHTTPClient(
            self._handle.base_url, timeout=_REQUEST_TIMEOUT, max_retries=0
        )

    def close(self) -> None:
        self._client = None
        if self._handle is not None:
            self._stop(self._handle, grace_s=10.0)
            self._handle = None

    def _fail(self, message: str, **facts: Any) -> ActuatorRefusal:
        return ActuatorRefusal(
            message,
            code="runtime_failed",
            facts={"runtime": self.runtime, "model": self.model_path.name, **facts},
        )

    def _post(self, endpoint: str, body: Mapping[str, Any]) -> tuple[dict[str, Any], float]:
        started = time.perf_counter()
        return dict(self._client.post(endpoint, json_body=body).json()), max(
            1e-6, time.perf_counter() - started
        )

    def _completion(self, answer: Mapping[str, Any]) -> tuple[Mapping[str, Any], str]:
        name = self.model_path.name
        if answer.get("error") is not None or answer.get("object") == "error":
            err = answer.get("error") or dict(answer)
            raise self._fail(
                f"{self.runtime} server returned an error for {name}: {err}", error=err
            )
        choices = answer.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        msg = choice.get("message") if isinstance(choice, Mapping) else None
        content = msg.get("content") if isinstance(msg, Mapping) else (choice or {}).get("text")
        ok = isinstance(content, str) or (
            isinstance(content, list)
            and bool(content)
            and all(isinstance(p, Mapping) and isinstance(p.get("text"), str) for p in content)
        )
        if ok:
            return choice, content_text(content)
        raise self._fail(
            f"{self.runtime} server returned missing or malformed choices for {name}.",
            reason="malformed_choices",
        )


class VllmSession(_ServedSession):
    runtime = "vllm"
    greedy = {"temperature": 0.0, "seed": 0}
    _start = staticmethod(vllm_server.start_vllm_server)
    _wait = staticmethod(vllm_server.wait_vllm_ready)
    _stop = staticmethod(vllm_server.stop_vllm_server)

    def __init__(
        self,
        model_path: Path,
        *,
        tokenizer: Any,
        context: int,
        folder: Path,
        log: Path,
        kv_quant: str | None = None,
        without_kernels: Sequence[str] = (),
        adapter: tuple[Path, int] | None = None,
    ) -> None:
        super().__init__(model_path, folder, log)
        self.tokenizer = tokenizer
        if without_kernels:
            prev = os.environ.get("VLLM_DISABLED_KERNELS", "").split(",")
            self.env = {
                "VLLM_DISABLED_KERNELS": ",".join(
                    dict.fromkeys(filter(None, [*prev, *without_kernels]))
                )
            }
        kv = estimate_kv_cache_bytes(model_path, context=context, kv_quant=kv_quant, concurrency=2)
        self.kv_cache_memory_bytes = kv
        needed = _model_weight_bytes(model_path) + kv + 2 * _GIB
        mem = vllm_server._proc.query_gpu_mem_bytes_nvidia_smi()
        req = min(0.85, max(0.15, needed / mem[1])) if mem and mem[1] > 0 else 0.5
        kv_opt = {"kv_cache_memory_bytes": kv} if _vllm_supports_kv_cache_memory_bytes() else {}
        self.argv = vllm_argv(
            model_path,
            port=self.port,
            context=context,
            kv_quant=kv_quant,
            adapter=adapter,
            max_num_seqs=4,
            gpu_memory_utilization=vllm_server.clamp_vllm_gpu_utilization(req),
            **kv_opt,
        )
        self._served = VLLM_ADAPTER if adapter else str(model_path)

    def open(self) -> None:
        if importlib.util.find_spec("vllm") is None:
            raise not_installed(
                "vLLM serving evaluation needs vLLM installed",
                "vllm",
                runtime="vllm",
                missing=["vllm"],
            )
        super().open()

    def ask(self, asked: Ask) -> Reply:
        plain = isinstance(asked.prompt, str)
        endpoint = "/v1/completions" if plain else "/v1/chat/completions"
        body = {
            **self.greedy,
            **({"prompt": asked.prompt} if plain else _laid_out(asked)),
            "max_tokens": asked.max_tokens,
            "model": self._served,
        }
        speeds: tuple[float | None, float | None] = (None, None)
        if asked.timed:
            text, finish, usage, seconds, first = self._stream(endpoint, body)
            if first is not None:
                read = usage.get("prompt_tokens") or 0
                wrote = usage.get("completion_tokens") or 0
                rest = seconds - first
                speeds = (
                    read / max(1e-6, first) if read else None,
                    (wrote - 1) / rest if wrote > 1 and rest > 1e-4 else None,
                )
        else:
            answer, seconds = self._post(endpoint, body)
            choice, text = self._completion(answer)
            finish = choice.get("finish_reason")
            usage = answer.get("usage") or {}
        tokens = self.tokenizer.encode(text, add_special_tokens=False)[: asked.max_tokens]
        return Reply(
            text,
            seconds,
            tokens,
            finish == "stop" if finish else len(tokens) < asked.max_tokens,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            *speeds,
        )

    def _stream(
        self, endpoint: str, body: Mapping[str, Any]
    ) -> tuple[str, str, Mapping[str, Any], float, float | None]:
        name = self.model_path.name
        req = {**body, "stream": True, "stream_options": {"include_usage": True}}
        shown: list[str] = []
        usage: Mapping[str, Any] = {}
        finish = ""
        first = None
        try:
            with self._client.stream("POST", endpoint, json_body=req) as stream:
                if not 200 <= stream.status < 300:
                    raise self._fail(
                        f"vLLM server returned HTTP {stream.status} for {name}.",
                        status=stream.status,
                    )
                for event in stream.events():
                    if event.data.strip() == "[DONE]":
                        break
                    part = json.loads(event.data)
                    error = part.get("error") or (part if event.event == "error" else None)
                    if error is not None:
                        raise self._fail(f"vLLM stream error for {name}: {error}", error=error)
                    usage = part.get("usage") or usage
                    for choice in part.get("choices") or ():
                        delta = choice.get("delta") or {}
                        text = choice.get("text") or delta.get("content") or ""
                        if first is None and (text or delta.get("reasoning_content")):
                            first = event.at - stream.started
                        shown.append(text)
                        finish = choice.get("finish_reason") or finish
                seconds = max(1e-6, time.perf_counter() - stream.started)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise self._fail(f"vLLM server stopped answering for {name}: {exc}") from exc
        if not finish:
            raise self._fail(
                f"vLLM stream ended without completion for {name}.", reason="premature_eof"
            )
        return "".join(shown), finish, usage, seconds, first


def vllm_argv(
    model_path: str | Path,
    *,
    port: int,
    context: int,
    kv_quant: str | None = None,
    adapter: tuple[Path, int] | None = None,
    **config: Any,
) -> list[str]:
    lora = (
        vllm_server.VllmLoraConfig(
            enable=True,
            max_lora_rank=vllm_server.round_vllm_lora_rank(adapter[1]),
            lora_modules=(f"{VLLM_ADAPTER}={adapter[0]}",),
        )
        if adapter is not None
        else None
    )
    server = vllm_server.VllmServerConfig(
        model=str(model_path),
        port=port,
        entrypoint="openai_api",
        max_model_len=context,
        kv_cache_dtype="fp8" if kv_quant == "fp8" else None,
        enable_prefix_caching=False,
        seed=0,
        lora=lora,
        **config,
    )
    return vllm_server.build_vllm_serve_cmd(server)[0]


class LlamaSession(_ServedSession):
    runtime = "llama"
    greedy = {"temperature": 0.0, "top_k": 1, "repeat_penalty": 1.0, "cache_prompt": False}
    _start = staticmethod(llama_server.start_llama_server)
    _wait = staticmethod(llama_server.wait_llama_server_ready)
    _stop = staticmethod(llama_server.stop_llama_server)

    def __init__(
        self,
        server: Path,
        model_path: Path,
        *,
        context: int,
        folder: Path,
        log: Path | None = None,
        kv_quant: str | None = None,
        cpu_moe: int | None = None,
        lora: Path | None = None,
    ) -> None:
        super().__init__(model_path, folder, folder / f"llama-{model_path.stem}.log")
        self.context = context
        self.patience = llama_server.scaled_llama_startup_timeout(model_path)
        self._kept_log = log
        self.argv = llama_server.build_llama_server_argv(
            server,
            model_path,
            port=self.port,
            context=context,
            kv_quant=kv_quant,
            cpu_moe=cpu_moe,
            lora_gguf=lora,
        )
        known = llama_server.llama_server_supported_flags(server)
        split = next((f for f in ("-sm", "--split-mode") if f in known), None)
        if split:
            self.argv += [split, "none"]
        if "--main-gpu" in known:
            self.argv += ["--main-gpu", "0"]

    def close(self) -> None:
        super().close()
        if self._kept_log is not None and self.log.is_file():
            with self._kept_log.open("a", encoding="utf-8") as kept:
                kept.write(
                    f"$ {shlex.join(self.argv)}\n{self.log.read_text(encoding='utf-8', errors='replace')}"
                )
        self.log.unlink(missing_ok=True)

    def tokenize(self, text: str, *, special: bool = False) -> list[int]:
        return list(
            self._post(
                "/tokenize", {"content": text, "add_special": special, "parse_special": special}
            )[0].get("tokens")
            or ()
        )

    def ask(self, asked: Ask) -> Reply:
        if isinstance(asked.prompt, str):
            return self.complete(asked)
        answer, seconds = self._post(
            "/v1/chat/completions",
            {**self.greedy, **_laid_out(asked), "max_tokens": asked.max_tokens},
        )
        choice, text = self._completion(answer)
        return self._reply(answer, text, seconds, [], choice.get("finish_reason") == "stop")

    def complete(self, asked: Ask) -> Reply:
        text = (
            asked.prompt
            if isinstance(asked.prompt, str)
            else str(self._post("/apply-template", _laid_out(asked))[0].get("prompt") or "")
        )
        ids = self.tokenize(text, special=True)
        room = max(1, self.context - asked.max_tokens - 1)
        if len(ids) > room:
            start = self.tokenize("", special=True)
            start = start if ids[: len(start)] == start else []
            ids = start + ids[len(ids) - room + len(start) :]
        answer, seconds = self._post(
            "/completion",
            {**self.greedy, "prompt": ids, "n_predict": asked.max_tokens, "return_tokens": True},
        )
        tokens = answer.get("tokens")
        if not isinstance(tokens, list):
            raise self._fail(
                f"{NOT_COMPARED}: llama-server returned no token ids for {self.model_path.name}."
            )
        stopped = answer.get("stop_type") == "eos"
        return self._reply(
            answer,
            str(answer.get("content") or ""),
            seconds,
            tokens[:-1] if stopped else tokens,
            stopped,
        )

    def _reply(
        self, answer: Mapping[str, Any], text: str, seconds: float, tokens: list[int], stopped: bool
    ) -> Reply:
        usage = answer.get("usage") or {}
        timings = answer.get("timings") or {}
        return Reply(
            text,
            seconds,
            tokens,
            stopped,
            timings.get("prompt_n") or usage.get("prompt_tokens"),
            timings.get("predicted_n", usage.get("completion_tokens")),
            positive(timings.get("prompt_per_second")),
            positive(timings.get("predicted_per_second")),
        )


def _preflight_logit_cache_disk(folder: Path, *, total_tokens: int, vocab_size: int) -> None:
    raw = total_tokens * vocab_size * 2
    need = raw + max(raw // 4, min(raw, 64 * _MIB))
    free = shutil.disk_usage(folder).free
    if need > free:
        raise refuse(
            f"caching float16 logits needs {need / _GIB:.2f} GiB in {folder}, only {free / _GIB:.2f} GiB free.",
            "disk_full",
            dir=str(folder),
            need_gib=round(need / _GIB, 2),
            free_gib=round(free / _GIB, 2),
        )
