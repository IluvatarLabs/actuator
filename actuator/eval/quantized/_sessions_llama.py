"""Loopback llama-server evaluation session and OpenAI-compatible chat payload parsers."""

from __future__ import annotations

import math
import shlex
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.quantized._metrics import _NOT_COMPARED
from actuator.runtime.llama_server import (
    LlamaServerHandle,
    build_llama_server_argv,
    find_free_local_port,
    llama_server_post_json,
    start_llama_server,
    stop_llama_server,
    wait_llama_server_ready,
)

_REQUEST_TIMEOUT = 1800.0
_SERVER_STARTUP_TIMEOUT = 900.0


def _extract_valid_chat_content(choice: Mapping[str, Any]) -> str | None:
    if "message" in choice:
        msg = choice["message"]
        if not isinstance(msg, Mapping) or "content" not in msg:
            return None
        raw = msg["content"]
        if isinstance(raw, str):
            return raw
        return (
            "".join(p["text"] for p in raw)
            if (
                isinstance(raw, list)
                and bool(raw)
                and all(isinstance(p, Mapping) and isinstance(p.get("text"), str) for p in raw)
            )
            else None
        )
    return choice["text"] if ("text" in choice and isinstance(choice["text"], str)) else None


def _validate_chat_json_payload(
    data: Any, *, model_name: str, runtime: str = "vllm"
) -> Mapping[str, Any]:
    if (
        not isinstance(data, Mapping)
        or data.get("error") is not None
        or str(data.get("object") or "").lower() == "error"
    ):
        err = data.get("error") if isinstance(data, Mapping) else data
        raise ActuatorRefusal(
            f"{runtime} server returned an error payload for {model_name}: {err}",
            code="runtime_failed",
            facts={"runtime": runtime, "model": model_name, "error": err},
        )
    choices = data.get("choices")
    if (
        not isinstance(choices, list)
        or not choices
        or not isinstance(choices[0], Mapping)
        or _extract_valid_chat_content(choices[0]) is None
    ):
        raise ActuatorRefusal(
            f"{runtime} server returned missing or malformed choices for {model_name}.",
            code="runtime_failed",
            facts={"runtime": runtime, "model": model_name, "reason": "malformed_choices"},
        )
    return data


def _extract_chat_reply_and_metrics(
    response: Mapping[str, Any], elapsed_s: float
) -> dict[str, Any]:
    choices = response.get("choices")
    content = (
        _extract_valid_chat_content(choices[0])
        if (isinstance(choices, list) and choices and isinstance(choices[0], Mapping))
        else None
    )
    if content is None:
        raise ActuatorRefusal(
            "Server returned missing or malformed chat message content.",
            code="runtime_failed",
            facts={"reason": "malformed_content"},
        )
    ok_int = lambda v, lo: (
        v if (isinstance(v, int) and not isinstance(v, bool) and v >= lo) else None
    )
    ok_pos = lambda v: (
        float(v)
        if (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0)
        else None
    )
    p_tps = g_tps = p_tok = c_tok = None
    timings = response.get("timings")
    if isinstance(timings, Mapping):
        p_tok = ok_int(timings.get("prompt_n"), 1)
        c_tok = ok_int(timings.get("predicted_n"), 0)
        p_tps = ok_pos(timings.get("prompt_per_second")) or (
            float(p_tok / (pms / 1000.0))
            if (p_tok and (pms := ok_pos(timings.get("prompt_ms"))))
            else None
        )
        g_tps = ok_pos(timings.get("predicted_per_second")) or (
            float(c_tok / (gms / 1000.0))
            if (c_tok and (gms := ok_pos(timings.get("predicted_ms"))))
            else None
        )
    usage = response.get("usage")
    if isinstance(usage, Mapping):
        p_tok = p_tok if p_tok is not None else ok_int(usage.get("prompt_tokens"), 1)
        c_tok = c_tok if c_tok is not None else ok_int(usage.get("completion_tokens"), 0)
    tot = (p_tok or 0) + (c_tok or 0)
    return {
        "text": content,
        "prompt_tok_s": p_tps,
        "gen_tok_s": g_tps,
        "end_to_end_tok_s": float(tot / elapsed_s) if (elapsed_s > 0 and tot > 0) else None,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
    }


class LlamaEvalSession:
    """Single-load loopback llama server session supporting rollouts, long-context, and agent eval."""

    def __init__(
        self,
        server_bin: Path,
        model_file: Path,
        *,
        context: int,
        kv_quant: str | None = None,
        cpu_moe: int | None = None,
        cwd: Path,
        log: Path | None = None,
        startup_timeout: float = _SERVER_STARTUP_TIMEOUT,
    ) -> None:
        self.model_file = model_file
        self.context = int(context)
        self.kv_quant = kv_quant
        self.cpu_moe = cpu_moe
        self.cwd = cwd
        self.log = log
        self.startup_timeout = float(startup_timeout)
        self.port = find_free_local_port()
        self.argv = build_llama_server_argv(
            server_bin,
            model_file,
            port=self.port,
            context=self.context,
            kv_quant=kv_quant,
            cpu_moe=cpu_moe,
        )
        self._srv_log = cwd / f"llama-eval-{self.port}.log"
        self._handle: LlamaServerHandle | None = None

    def __enter__(self) -> LlamaEvalSession:
        self._handle = start_llama_server(
            self.argv, port=self.port, cwd=self.cwd, log_path=self._srv_log
        )
        try:
            wait_llama_server_ready(
                self._handle, timeout_s=self.startup_timeout, poll_interval_s=0.2
            )
            return self
        except (RuntimeError, TimeoutError) as exc:
            self.close()
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: llama server failed to start for {self.model_file.name}: {exc}",
                code="runtime_failed",
                facts={"runtime": "gguf", "model": self.model_file.name, "port": self.port},
            ) from exc
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._handle is not None:
            stop_llama_server(self._handle, grace_s=5.0)
            self._handle = None
        if self._srv_log.is_file():
            if self.log is not None:
                with self.log.open("a", encoding="utf-8") as fh:
                    fh.write(
                        (
                            f"$ {shlex.join(self.argv)}\n"
                            f"{self._srv_log.read_text(encoding='utf-8', errors='replace')}"
                        )
                    )
            self._srv_log.unlink(missing_ok=True)

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def count_tokens(self, text: str) -> int:
        assert self._handle is not None
        resp = llama_server_post_json(
            self._handle.base_url,
            "/tokenize",
            {"content": text, "add_special": False, "parse_special": False},
            timeout_s=30.0,
        )
        tokens = resp.get("tokens")
        if isinstance(tokens, list) and tokens:
            return len(tokens)
        raise ValueError("tokenize endpoint returned no tokens")

    def probe_tokenize(self) -> bool:
        try:
            return self.count_tokens("archive check") > 0
        except (OSError, ValueError, ActuatorRefusal):
            return False

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int,
        template_kwargs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert self._handle is not None
        payload: dict[str, Any] = {
            "messages": [dict(m) for m in messages],
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "cache_prompt": False,
        }
        if template_kwargs:
            payload["chat_template_kwargs"] = dict(template_kwargs)
        t0 = time.perf_counter()
        resp = llama_server_post_json(
            self._handle.base_url, "/v1/chat/completions", payload, timeout_s=_REQUEST_TIMEOUT
        )
        return _extract_chat_reply_and_metrics(
            _validate_chat_json_payload(resp, model_name=self.model_file.name, runtime="llama"),
            max(1e-6, time.perf_counter() - t0),
        )

    def rollouts(
        self,
        prompts: Sequence[str | Sequence[Mapping[str, Any]]],
        *,
        rollout_tokens: int,
        template_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[list[list[int]], list[str], list[bool]]:
        assert self._handle is not None
        seqs = []
        texts = []
        eos = []
        for prompt in prompts:
            if isinstance(prompt, str):
                resp = llama_server_post_json(
                    self._handle.base_url,
                    "/completion",
                    {
                        "prompt": prompt,
                        "n_predict": int(rollout_tokens),
                        "temperature": 0.0,
                        "top_k": 1,
                        "repeat_penalty": 1.0,
                        "cache_prompt": False,
                        "return_tokens": True,
                    },
                    timeout_s=_REQUEST_TIMEOUT,
                )
                text = str(resp.get("content") or "")
                toks = (
                    [int(t) for t in resp["tokens"]] if isinstance(resp.get("tokens"), list) else []
                )
                stopped = bool(resp.get("stopped_eos") or resp.get("stop_type") == "eos")
            else:
                payload: dict[str, Any] = {
                    "messages": [dict(m) for m in prompt],
                    "max_tokens": int(rollout_tokens),
                    "temperature": 0.0,
                    "top_k": 1,
                    "repeat_penalty": 1.0,
                    "cache_prompt": False,
                    "return_tokens": True,
                }
                if template_kwargs:
                    payload["chat_template_kwargs"] = dict(template_kwargs)
                resp = llama_server_post_json(
                    self._handle.base_url,
                    "/v1/chat/completions",
                    payload,
                    timeout_s=_REQUEST_TIMEOUT,
                )
                choice = _validate_chat_json_payload(
                    resp, model_name=self.model_file.name, runtime="llama"
                )["choices"][0]
                text = _extract_valid_chat_content(choice) or ""
                toks = (
                    [int(t) for t in choice["tokens"]]
                    if isinstance(choice.get("tokens"), list)
                    else []
                )
                stopped = str(choice.get("finish_reason") or "") == "stop"
            if not toks and text:
                try:
                    toks = [
                        int(t)
                        for t in (
                            llama_server_post_json(
                                self._handle.base_url,
                                "/tokenize",
                                {"content": text, "add_special": False, "parse_special": False},
                                timeout_s=30.0,
                            ).get("tokens")
                            or ()
                        )
                    ]
                except (ActuatorRefusal, OSError, ValueError):
                    toks = []
            seqs.append(toks[: int(rollout_tokens)])
            texts.append(text)
            eos.append(stopped)
        return seqs, texts, eos
