"""vLLM evaluation server session and isolated greedy-rollout subprocess helpers."""

from __future__ import annotations

import contextlib
import http.client
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, install_command
from actuator.eval.quantized import _sessions_llama as _sl
from actuator.eval.quantized._metrics import _NOT_COMPARED, _vllm_kv_cache_dtype
from actuator.net.ssrf import (
    REDIRECT_STATUSES,
    SSRFError,
    open_pinned_connection,
    validate_url_target,
)
from actuator.runtime._process import loopback_post_json
from actuator.runtime.llama_server import find_free_local_port
from actuator.runtime.vllm_server import (
    VllmLoraConfig,
    VllmServerConfig,
    VllmServerHandle,
    build_vllm_serve_cmd,
    clamp_vllm_gpu_utilization,
    round_vllm_lora_rank,
    start_vllm_server,
    stop_vllm_server,
    wait_vllm_ready,
)

_VLLM_ROLLOUTS = "vllm-rollouts"
_VLLM_KV_FLOOR = 2 << 30
_VLLM_OVERHEAD = 3 << 30
_CUTLASS_INT8 = "CutlassInt8ScaledMMLinearKernel"
_ERROR_LINE = re.compile(r"[A-Za-z_][\w.]*(?:Error|Exception): .+")
_LOG_PREFIX = re.compile(r"^\(\w+ pid=\d+\)\s+(?:\w+\s+\S+\s+\S+\s+\[[^\]]*\]\s+)?")

vllm_max_lora_rank = round_vllm_lora_rank


def build_vllm_server_argv(
    model_path: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int,
    max_model_len: int,
    kv_quant: str | None = None,
    python_exe: str | None = None,
    gpu_memory_utilization: float | None = None,
    adapter_path: str | Path | None = None,
    max_lora_rank: int | None = None,
    adapter_name: str = "eora",
) -> list[str]:
    """Construct OpenAI-compatible vLLM argv via :func:`actuator.runtime.vllm_server.build_vllm_serve_cmd`."""
    if not isinstance(max_model_len, int) or isinstance(max_model_len, bool) or max_model_len <= 0:
        raise ActuatorRefusal(
            f"vLLM max_model_len must be a positive integer, got {max_model_len!r}."
        )
    lora = (
        VllmLoraConfig(
            enable=True,
            max_lora_rank=round_vllm_lora_rank(max_lora_rank),
            lora_modules=(f"{adapter_name}={adapter_path}",),
        )
        if adapter_path is not None
        else None
    )
    cfg = VllmServerConfig(
        model=str(model_path),
        host=host,
        port=int(port),
        entrypoint="openai_api",
        python_exe=python_exe,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=int(max_model_len),
        kv_cache_dtype="fp8"
        if (kv_quant is not None and str(kv_quant).strip().lower() == "fp8")
        else None,
        enable_prefix_caching=False,
        seed=0,
        lora=lora,
    )
    return build_vllm_serve_cmd(cfg)[0]


class _StreamUnsupportedError(Exception):
    """Sentinel raised when a local vLLM endpoint rejects streaming with HTTP 400."""


class VllmEvalSession:
    """Single-load managed or external OpenAI-compatible vLLM session using :mod:`actuator.runtime.vllm_server`."""

    def __init__(
        self,
        model_path: Path,
        *,
        max_model_len: int,
        kv_quant: str | None = None,
        base_url: str | None = None,
        cwd: Path,
        log_path: Path | None = None,
        disabled_kernels: Sequence[str] = (),
        adapter_path: str | Path | None = None,
        max_lora_rank: int | None = None,
        adapter_name: str = "eora",
    ) -> None:
        self.model_path = model_path
        self.max_model_len = int(max_model_len)
        self.kv_quant = kv_quant
        self.external_base_url = base_url.rstrip("/").removesuffix("/v1") if base_url else None
        self.cwd = cwd
        self.disabled_kernels = tuple(disabled_kernels)
        self.adapter_path = (
            Path(adapter_path).expanduser().absolute() if adapter_path is not None else None
        )
        if self.external_base_url is not None and self.adapter_path is not None:
            raise ActuatorRefusal(
                (
                    f"Cannot evaluate PEFT/EoRA adapter {self.adapter_path} against external "
                    f"vLLM server {self.external_base_url}."
                ),
                code="compat_conflict",
                facts={
                    "vllm_base_url": self.external_base_url,
                    "adapter_path": str(self.adapter_path),
                },
            )
        self.max_lora_rank = (
            round_vllm_lora_rank(max_lora_rank) if self.adapter_path is not None else max_lora_rank
        )
        self.adapter_name = adapter_name if self.adapter_path is not None else None
        self.port = find_free_local_port() if self.external_base_url is None else 0
        self.base_url = self.external_base_url or f"http://127.0.0.1:{self.port}"
        self.gpu_memory_utilization = (
            None if self.external_base_url is not None else clamp_vllm_gpu_utilization(0.9)
        )
        self.argv = (
            []
            if self.external_base_url is not None
            else build_vllm_server_argv(
                model_path,
                port=self.port,
                max_model_len=self.max_model_len,
                kv_quant=self.kv_quant,
                gpu_memory_utilization=self.gpu_memory_utilization,
                adapter_path=self.adapter_path,
                max_lora_rank=self.max_lora_rank,
                adapter_name=adapter_name,
            )
        )
        self._srv_log = log_path or (cwd / f"vllm-server-{self.port}.log")
        self._handle: VllmServerHandle | None = None
        self._served_model = self.adapter_name or str(model_path)

    def __enter__(self) -> VllmEvalSession:
        if self.external_base_url is not None:
            self._discover_served_model()
            return self
        if importlib.util.find_spec("vllm") is None:
            raise ActuatorRefusal(
                f"vLLM serving evaluation needs vLLM installed: {install_command('vllm')}",
                code="engine_missing",
                facts={"runtime": "vllm", "missing": ["vllm"]},
                remedies=({"command": install_command("vllm")},),
            )
        env: dict[str, str] = {}
        if self.disabled_kernels:
            existing = [k for k in os.environ.get("VLLM_DISABLED_KERNELS", "").split(",") if k]
            env["VLLM_DISABLED_KERNELS"] = ",".join(
                dict.fromkeys([*existing, *self.disabled_kernels])
            )
        self._handle = start_vllm_server(
            self.argv, port=self.port, env=env, cwd=self.cwd, log_path=self._srv_log
        )
        try:
            wait_vllm_ready(
                self._handle, timeout_s=_sl._SERVER_STARTUP_TIMEOUT, poll_interval_s=0.5
            )
            self._discover_served_model()
            return self
        except (RuntimeError, TimeoutError) as exc:
            self.close()
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: vLLM server failed to start for {self.model_path.name}: {exc}",
                code="runtime_failed",
                facts={
                    "runtime": "vllm",
                    "model": self.model_path.name,
                    "port": self.port,
                    "log": str(self._srv_log),
                },
            ) from exc
        except BaseException:
            self.close()
            raise

    def _post_json(
        self, endpoint: str, payload: Mapping[str, Any], *, timeout: float
    ) -> dict[str, Any]:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        if self.external_base_url is None:
            return loopback_post_json(url, payload, timeout=timeout)
        from actuator.eval.providers._http import http_post_json

        return http_post_json(url, payload, timeout=timeout, allow_loopback=True, max_retries=0)

    def _discover_served_model(self) -> None:
        if self.adapter_name is not None:
            self._served_model = self.adapter_name
            return
        from actuator.eval.providers._http import http_get_json

        try:
            models = (
                http_get_json(f"{self.base_url}/v1/models", timeout=5.0, allow_loopback=True).get(
                    "data"
                )
                or ()
            )
            if models and isinstance(models[0], Mapping) and models[0].get("id"):
                self._served_model = str(models[0]["id"])
        except (OSError, ValueError, RuntimeError):
            pass

    def close(self) -> None:
        if self._handle is not None:
            stop_vllm_server(self._handle, grace_s=10.0)
            self._handle = None

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def probe_tokenize(
        self, *, template_kwargs: Mapping[str, Any] | None = None
    ) -> tuple[Callable[[str], int] | None, Callable[[Sequence[Mapping[str, Any]]], int] | None]:
        def _count_txt(text: str) -> int:
            r = self._post_json(
                "/tokenize",
                {"model": self._served_model, "prompt": text, "add_special_tokens": False},
                timeout=30.0,
            )
            return (
                int(r["count"])
                if isinstance(r.get("count"), int) and r["count"] > 0
                else len(r.get("tokens") or ())
            )

        def _count_msg(msgs: Sequence[Mapping[str, Any]]) -> int:
            pl: dict[str, Any] = {
                "model": self._served_model,
                "messages": [dict(m) for m in msgs],
                "add_generation_prompt": True,
            }
            if template_kwargs:
                pl["chat_template_kwargs"] = dict(template_kwargs)
            r = self._post_json("/tokenize", pl, timeout=30.0)
            return (
                int(r["count"])
                if isinstance(r.get("count"), int) and r["count"] > 0
                else len(r.get("tokens") or ())
            )

        txt_fn = msg_fn = None
        with contextlib.suppress(OSError, ValueError, KeyError, RuntimeError):
            txt_fn = _count_txt if _count_txt("archive check") > 0 else None
        with contextlib.suppress(OSError, ValueError, KeyError, RuntimeError):
            msg_fn = (
                _count_msg
                if _count_msg([{"role": "user", "content": "archive check"}]) > 0
                else None
            )
        return txt_fn, msg_fn

    def _parse_sse_event(self, ds: str, current_event: str) -> Mapping[str, Any]:
        m_name = self.model_path.name
        try:
            ev = json.loads(ds)
        except ValueError as exc:
            if current_event == "error":
                raise ActuatorRefusal(
                    f"vLLM stream reported an error for {m_name}: {ds[:200]}",
                    code="runtime_failed",
                    facts={"runtime": "vllm", "model": m_name, "error": ds[:200]},
                ) from exc
            raise ActuatorRefusal(
                f"vLLM server emitted malformed SSE JSON for {m_name}.",
                code="runtime_failed",
                facts={"runtime": "vllm", "model": m_name, "reason": "malformed_sse"},
            ) from exc
        if not isinstance(ev, Mapping):
            raise ActuatorRefusal(
                f"vLLM server emitted non-object SSE event for {m_name}.",
                code="runtime_failed",
                facts={"runtime": "vllm", "model": m_name, "reason": "malformed_sse"},
            )
        if (
            current_event == "error"
            or ev.get("error") is not None
            or str(ev.get("object") or "").lower() == "error"
        ):
            err_val = ev.get("error") if ev.get("error") is not None else dict(ev)
            raise ActuatorRefusal(
                f"vLLM stream reported an error for {m_name}: {err_val}",
                code="runtime_failed",
                facts={"runtime": "vllm", "model": m_name, "error": err_val},
            )
        return ev

    def _consume_sse_choices(
        self, ev: Mapping[str, Any], chunks: list[str], t_first: float | None
    ) -> tuple[bool, bool, float | None]:
        m_name = self.model_path.name
        choices = ev.get("choices")
        if choices is None or choices == []:
            return False, False, t_first

        def _bad(what: str) -> Any:
            raise ActuatorRefusal(
                f"vLLM server emitted {what} for {m_name}.",
                code="runtime_failed",
                facts={"runtime": "vllm", "model": m_name, "reason": "malformed_sse"},
            )

        if not isinstance(choices, list) or not isinstance(choices[0], Mapping):
            _bad("malformed SSE choices")
        first = choices[0]
        fr = first.get("finish_reason")
        delta = first.get("delta")
        if fr is not None and not isinstance(fr, str):
            _bad("malformed SSE finish_reason")
        if delta is not None and not isinstance(delta, Mapping):
            _bad("malformed SSE delta")
        saw_finish = saw_valid = bool(fr)
        if isinstance(delta, Mapping):
            for key, is_content in (("content", True), ("reasoning_content", False)):
                if key in delta and delta[key] is not None:
                    val = delta[key]
                    if not isinstance(val, str):
                        _bad(f"non-string SSE {key}")
                    saw_valid = True
                    if val:
                        t_first = t_first or time.perf_counter()
                        if is_content:
                            chunks.append(val)
        return saw_valid, saw_finish, t_first

    def _chat_stream(self, payload: dict[str, Any]) -> dict[str, Any]:
        target = validate_url_target(
            f"{self.base_url}/v1/chat/completions", allow_loopback=True, resolve_dns=True
        )
        body = json.dumps(
            {**payload, "stream": True, "stream_options": {"include_usage": True}}
        ).encode("utf-8")
        headers = {
            "Host": target.host_header,
            "Content-Type": "application/json",
            "Content-Length": str(len(body)),
            "Accept": "text/event-stream, application/json",
        }
        t0 = time.perf_counter()
        t_first = None
        chunks = []
        usage = None
        timings = None
        saw_done = False
        saw_finish = False
        saw_valid_choice = False
        current_event = ""
        conn = open_pinned_connection(target, timeout=_sl._REQUEST_TIMEOUT)
        try:
            conn.request("POST", target.path_and_query, body=body, headers=headers)
            resp = conn.getresponse()
            if resp.status in REDIRECT_STATUSES:
                raise SSRFError(
                    f"Refusing HTTP {resp.status} redirect from {target.safe_url!r}.",
                    facts={
                        "url": target.safe_url,
                        "status_code": resp.status,
                        "location": resp.getheader("Location") or "",
                    },
                )
            if resp.status in (400, 422, 501):
                raise _StreamUnsupportedError()
            if not (200 <= resp.status < 300):
                raise ActuatorRefusal(
                    f"vLLM server returned HTTP {resp.status} for {self.model_path.name}.",
                    code="runtime_failed",
                    facts={"runtime": "vllm", "model": self.model_path.name, "status": resp.status},
                )
            if "text/event-stream" not in str(resp.getheader("Content-Type") or "").lower():
                parsed_resp = _sl._validate_chat_json_payload(
                    json.loads(resp.read().decode("utf-8")), model_name=self.model_path.name
                )
                return _sl._extract_chat_reply_and_metrics(
                    parsed_resp, max(1e-6, time.perf_counter() - t0)
                )
            while raw := resp.readline():
                ln = raw.decode("utf-8", errors="replace").strip()
                if not ln:
                    current_event = ""
                elif ln.startswith("event:"):
                    current_event = ln[6:].strip().lower()
                elif ln.startswith("data:"):
                    ds = ln[5:].strip()
                    if ds == "[DONE]":
                        saw_done = True
                        break
                    ev = self._parse_sse_event(ds, current_event)
                    usage = ev["usage"] if isinstance(ev.get("usage"), Mapping) else usage
                    timings = ev["timings"] if isinstance(ev.get("timings"), Mapping) else timings
                    vc, sf, t_first = self._consume_sse_choices(ev, chunks, t_first)
                    saw_valid_choice = saw_valid_choice or vc
                    saw_finish = saw_finish or sf
        finally:
            conn.close()
        if not (saw_valid_choice and (saw_done or saw_finish)):
            reason = "premature_eof" if not (saw_done or saw_finish) else "empty_stream"
            raise ActuatorRefusal(
                f"vLLM stream ended without a valid completion for {self.model_path.name}.",
                code="runtime_failed",
                facts={"runtime": "vllm", "model": self.model_path.name, "reason": reason},
            )
        t_end = time.perf_counter()
        elapsed = max(1e-6, t_end - t0)
        text = "".join(chunks)
        if timings is not None:
            return _sl._extract_chat_reply_and_metrics(
                {
                    "choices": [{"message": {"content": text}}],
                    "timings": dict(timings),
                    **({"usage": dict(usage)} if usage else {}),
                },
                elapsed,
            )
        pt = (
            usage.get("prompt_tokens")
            if isinstance(usage, Mapping)
            and isinstance(usage.get("prompt_tokens"), int)
            and usage["prompt_tokens"] > 0
            else None
        )
        ct = (
            usage.get("completion_tokens")
            if isinstance(usage, Mapping)
            and isinstance(usage.get("completion_tokens"), int)
            and usage["completion_tokens"] >= 0
            else None
        )
        p_tps = float(pt / max(1e-6, t_first - t0)) if (t_first is not None and pt) else None
        g_tps = (
            float((ct - 1) / (t_end - t_first))
            if (t_first is not None and ct and ct >= 2 and (t_end - t_first) > 1e-4)
            else None
        )
        tot = (pt or 0) + (ct or 0)
        return {
            "text": text,
            "prompt_tok_s": p_tps,
            "gen_tok_s": g_tps,
            "end_to_end_tok_s": float(tot / elapsed) if tot > 0 else None,
            "prompt_tokens": pt,
            "completion_tokens": ct,
        }

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int,
        template_kwargs: Mapping[str, Any] | None = None,
        measure_phases: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._served_model,
            "messages": [dict(m) for m in messages],
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "seed": 0,
        }
        if template_kwargs:
            payload["chat_template_kwargs"] = dict(template_kwargs)
        if measure_phases:
            try:
                return self._chat_stream(payload)
            except _StreamUnsupportedError:
                pass
            except (OSError, ValueError, http.client.HTTPException) as exc:
                raise ActuatorRefusal(
                    f"vLLM server stopped answering for {self.model_path.name}: {exc}",
                    code="runtime_failed",
                    facts={"runtime": "vllm", "model": self.model_path.name},
                ) from exc
        t0 = time.perf_counter()
        resp = self._post_json("/v1/chat/completions", payload, timeout=_sl._REQUEST_TIMEOUT)
        return _sl._extract_chat_reply_and_metrics(
            _sl._validate_chat_json_payload(resp, model_name=self.model_path.name),
            max(1e-6, time.perf_counter() - t0),
        )


def _weights_bytes(model_path: Path) -> int:
    return sum(
        p.stat().st_size
        for p in (list(model_path.glob("*.safetensors")) or list(model_path.glob("*.bin")))
    )


def _int8_activations(model_path: Path) -> bool:
    try:
        cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    groups = (cfg.get("quantization_config") or {}).get("config_groups") or {}
    return any(
        isinstance(g, dict)
        and isinstance(a := g.get("input_activations"), dict)
        and a.get("type") == "int"
        and a.get("num_bits") == 8
        for g in (groups.values() if isinstance(groups, dict) else ())
    )


def _fits_in_vllm(model_path: Path, free: int) -> bool:
    return _weights_bytes(model_path) + _VLLM_KV_FLOOR + _VLLM_OVERHEAD <= free


def _vllm_kv_cache_bytes(
    model_path: Path, *, sequences: int, max_model_len: int, kv_quant: str | None, room: int
) -> int | None:
    try:
        cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    layers = text.get("num_hidden_layers")
    heads = text.get("num_attention_heads")
    kv_heads = text.get("num_key_value_heads") or heads
    head_dim = text.get("head_dim") or (
        int(text.get("hidden_size") or 0) // heads if (isinstance(heads, int) and heads > 0) else 0
    )
    if not all(isinstance(v, int) and v > 0 for v in (layers, kv_heads, head_dim)):
        return None
    dtype = str(text.get("torch_dtype") or text.get("dtype") or cfg.get("torch_dtype") or "")
    width = 1 if kv_quant == "fp8" else (4 if dtype == "float32" else 2)
    need = max(
        _VLLM_KV_FLOOR,
        int(1.25 * 2 * layers * kv_heads * head_dim * width * sequences * (max_model_len + 16)),
    )
    return need if need <= room else None


def _vllm_error_lines(log: str, limit: int = 4) -> list[str]:
    found = [
        ln
        for raw in log.splitlines()
        if _ERROR_LINE.fullmatch(ln := _LOG_PREFIX.sub("", raw).strip())
    ]
    return list(dict.fromkeys(found))[-limit:]


def _end_ids(tokenizer: Any, model_path: Path) -> list[int]:
    ids: set[int] = set()
    raw = [getattr(tokenizer, "eos_token_id", None)]
    gc_p = model_path / "generation_config.json"
    if gc_p.is_file():
        with contextlib.suppress(OSError, ValueError, AttributeError):
            raw.append(json.loads(gc_p.read_text(encoding="utf-8")).get("eos_token_id"))
    for v in raw:
        ids.update(
            [v]
            if isinstance(v, int)
            else ([int(x) for x in v if isinstance(x, int)] if isinstance(v, (list, tuple)) else ())
        )
    return sorted(ids)


def _vllm_greedy_rollouts(
    model_path: Path,
    prompts: Sequence[str],
    rollout_tokens: int,
    *,
    end_ids: Sequence[int],
    max_model_len: int,
    log_path: Path,
    opts: Mapping[str, Any] | None = None,
) -> tuple[list[list[int]], list[str], list[bool], float | None, float | None]:
    cfg = opts or {}
    kv_dt = _vllm_kv_cache_dtype(cfg.get("kv_quant"))
    speed = bool(cfg.get("speed", False))
    disabled_kernels = tuple(cfg.get("disabled_kernels") or ())
    prompt_token_ids = cfg.get("prompt_token_ids")
    adapter_path = cfg.get("adapter_path")
    adapter_rank = cfg.get("adapter_rank")
    with tempfile.TemporaryDirectory(
        prefix="actuator-vllm-", ignore_cleanup_errors=True
    ) as work_str:
        work = Path(work_str)
        spec_f = work / "spec.json"
        out_f = work / "out.json"
        payload: dict[str, Any] = {
            "model": str(model_path),
            "prompts": list(prompts),
            "rollout_tokens": int(rollout_tokens),
            "end_ids": [int(i) for i in end_ids],
            "max_model_len": int(max_model_len),
            "kv_quant": kv_dt,
            "speed": bool(speed),
        }
        if prompt_token_ids is not None:
            payload["prompt_token_ids"] = [[int(t) for t in ids] for ids in prompt_token_ids]
        if adapter_path is not None:
            payload.update(
                {
                    "adapter_path": str(adapter_path),
                    "max_lora_rank": round_vllm_lora_rank(adapter_rank),
                }
            )
        spec_f.write_text(json.dumps(payload), encoding="utf-8")
        env = dict(os.environ)
        if disabled_kernels:
            named = [k for k in env.get("VLLM_DISABLED_KERNELS", "").split(",") if k]
            env["VLLM_DISABLED_KERNELS"] = ",".join(dict.fromkeys([*named, *disabled_kernels]))
        with log_path.open("w", encoding="utf-8") as sink:
            done = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "actuator.eval.quantized",
                    _VLLM_ROLLOUTS,
                    str(spec_f),
                    str(out_f),
                ],
                stdout=sink,
                stderr=subprocess.STDOUT,
                check=False,
                env=env,
            )
        if done.returncode != 0 or not out_f.is_file():
            errs = _vllm_error_lines(log_path.read_text(encoding="utf-8", errors="replace"))
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: vLLM stopped (exit {done.returncode}) on {model_path.name}:\n"
                + ("\n".join(f"  {ln}" for ln in errs) or "  (no error line)")
                + f"\nLog: {log_path}",
                code="runtime_failed",
                facts={
                    "runtime": "vllm",
                    "model": model_path.name,
                    "exit": done.returncode,
                    "log": str(log_path),
                },
            )
        res = json.loads(out_f.read_text(encoding="utf-8"))
    log_path.unlink(missing_ok=True)
    return (
        [list(s) for s in res["token_seqs"]],
        list(res["texts"]),
        list(res["stopped"]),
        res.get("prompt_tps"),
        res.get("gen_tps"),
    )


def _vllm_rollouts_child(spec_path: Path, out_path: Path) -> None:
    import torch
    import vllm

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    prompts = list(spec["prompts"])
    raw_ids = spec.get("prompt_token_ids")
    inputs: Any = (
        [{"prompt_token_ids": [int(t) for t in ids]} for ids in raw_ids]
        if (isinstance(raw_ids, list) and len(raw_ids) == len(prompts))
        else prompts
    )
    model_path = Path(spec["model"])
    kv_dt = _vllm_kv_cache_dtype(spec.get("kv_quant"))
    free, total = torch.cuda.mem_get_info()
    if total <= 0 or (raw_share := free / total - 0.04) <= 0.05:
        raise ActuatorRefusal(
            (
                f"{_NOT_COMPARED}: insufficient free GPU VRAM for vLLM rollouts on "
                f"{model_path.name} ({free / (1 << 30):.2f} / {total / (1 << 30):.2f} GiB "
                "free)."
            ),
            code="out_of_memory",
            facts={
                "runtime": "vllm",
                "model": model_path.name,
                "free_bytes": int(free),
                "total_bytes": int(total),
            },
        )
    share = min(0.9, raw_share)
    weights = _weights_bytes(model_path)
    kw: dict[str, Any] = {
        "model": str(model_path),
        "max_model_len": int(spec["max_model_len"]),
        "gpu_memory_utilization": share,
        "enable_prefix_caching": False,
        "seed": 0,
        "kv_cache_dtype": kv_dt,
    }
    kv_b = _vllm_kv_cache_bytes(
        model_path,
        sequences=len(prompts),
        max_model_len=int(spec["max_model_len"]),
        kv_quant=kv_dt,
        room=int(share * total) - weights - _VLLM_OVERHEAD,
    )
    if (kv_b) is not None:
        kw.update(
            {
                "kv_cache_memory_bytes": kv_b,
                "gpu_memory_utilization": (weights + kv_b + _VLLM_OVERHEAD) / total,
            }
        )
    gen_kw: dict[str, Any] = {}
    raw_adp = spec.get("adapter_path")
    if isinstance(raw_adp, str) and raw_adp.strip():
        from vllm.lora.request import LoRARequest

        kw.update(
            {"enable_lora": True, "max_lora_rank": round_vllm_lora_rank(spec.get("max_lora_rank"))}
        )
        gen_kw["lora_request"] = LoRARequest("eora", 1, raw_adp)
    llm = vllm.LLM(**kw)
    end_ids = {int(i) for i in spec["end_ids"]}
    rtok = int(spec["rollout_tokens"])
    p_tps = None
    if spec.get("speed"):
        t0 = time.perf_counter()
        first = llm.generate(inputs, vllm.SamplingParams(temperature=0.0, max_tokens=1), **gen_kw)
        el = time.perf_counter() - t0
        pt = sum(len(item.prompt_token_ids or ()) for item in first)
        p_tps = float(pt / el) if (el > 0 and pt) else None
    t0 = time.perf_counter()
    outputs = llm.generate(inputs, vllm.SamplingParams(temperature=0.0, max_tokens=rtok), **gen_kw)
    el = time.perf_counter() - t0
    seqs = []
    texts = []
    stopped = []
    gen_n = 0
    for item in outputs:
        comp = item.outputs[0]
        raw = [int(t) for t in comp.token_ids]
        gen_n += len(raw)
        seq = []
        ended = False
        for t in raw:
            if t in end_ids:
                ended = True
                break
            seq.append(t)
        seqs.append(seq[:rtok])
        texts.append(str(comp.text or ""))
        stopped.append(ended or (comp.finish_reason == "stop" and comp.stop_reason is None))
    out_path.write_text(
        json.dumps(
            {
                "token_seqs": seqs,
                "texts": texts,
                "stopped": stopped,
                "prompt_tps": p_tps,
                "gen_tps": float(gen_n / el) if (spec.get("speed") and el > 0 and gen_n) else None,
            },
            allow_nan=False,
        ),
        encoding="utf-8",
    )
