"""Single-load evaluation sessions for llama-server, vLLM, and Transformers/TorchAO.

Delegates all server launching and health/shutdown lifecycles to the canonical runtime
primitives (:mod:`actuator.runtime.llama_server` and :mod:`actuator.runtime.vllm_server`)
so zero duplicate launchers exist in ``actuator/eval/quantized/``.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import re
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, install_command
from actuator.eval.quantized._metrics import _NOT_COMPARED, _render_rollout_prompt
from actuator.eval.quantized._sessions_llama import (
    _REQUEST_TIMEOUT as _REQUEST_TIMEOUT,
    _SERVER_STARTUP_TIMEOUT as _SERVER_STARTUP_TIMEOUT,
    LlamaEvalSession as LlamaEvalSession,
    _extract_chat_reply_and_metrics as _extract_chat_reply_and_metrics,
    _extract_valid_chat_content as _extract_valid_chat_content,
    _validate_chat_json_payload as _validate_chat_json_payload,
)
from actuator.eval.quantized._sessions_vllm import (
    _CUTLASS_INT8 as _CUTLASS_INT8,
    _ERROR_LINE as _ERROR_LINE,
    _LOG_PREFIX as _LOG_PREFIX,
    _VLLM_KV_FLOOR as _VLLM_KV_FLOOR,
    _VLLM_OVERHEAD as _VLLM_OVERHEAD,
    _VLLM_ROLLOUTS as _VLLM_ROLLOUTS,
    VllmEvalSession as VllmEvalSession,
    _StreamUnsupportedError as _StreamUnsupportedError,
    _end_ids as _end_ids,
    _fits_in_vllm as _fits_in_vllm,
    _int8_activations as _int8_activations,
    _vllm_error_lines as _vllm_error_lines,
    _vllm_greedy_rollouts as _vllm_greedy_rollouts,
    _vllm_kv_cache_bytes as _vllm_kv_cache_bytes,
    _vllm_rollouts_child as _vllm_rollouts_child,
    _weights_bytes as _weights_bytes,
    build_vllm_server_argv as build_vllm_server_argv,
    vllm_max_lora_rank as vllm_max_lora_rank,
)


def _canonical_torch_dtype(dtype: Any) -> str:
    raw = str(dtype or "").strip().lower().removeprefix("torch.")
    return {
        "bfloat16": "bf16",
        "bf16": "bf16",
        "float16": "f16",
        "fp16": "f16",
        "half": "f16",
        "f16": "f16",
        "float32": "f32",
        "fp32": "f32",
        "float": "f32",
        "f32": "f32",
    }.get(raw, raw or "unknown")


def _observed_model_dtype(model: Any) -> str:
    raw = getattr(model, "dtype", None)
    if raw is None and callable(getattr(model, "parameters", None)):
        try:
            raw = getattr(next(iter(model.parameters()), None), "dtype", None)
        except (StopIteration, RuntimeError):
            raw = None
    if raw is None:
        cfg = getattr(model, "config", None)
        if cfg is not None:
            raw = getattr(cfg, "torch_dtype", None) or getattr(cfg, "dtype", None)
    return _canonical_torch_dtype(raw)


def _validate_torchao_kv_quant(observed_dtype: str, requested_kv_quant: str | int | None) -> str:
    obs = _canonical_torch_dtype(observed_dtype)
    if requested_kv_quant is None:
        return obs
    if _canonical_torch_dtype(requested_kv_quant) != obs:
        raise ActuatorRefusal(
            (
                f"TorchAO uses the model's native KV-cache dtype ({obs}), so --kv-quant "
                f"{requested_kv_quant!r} cannot be applied."
            ),
            code="compat_conflict",
            facts={
                "runtime": "torchao",
                "requested_kv_quant": str(requested_kv_quant),
                "observed_kv_dtype": obs,
            },
        )
    return obs


def _precheck_torchao_kv_request(requested_kv_quant: str | int | None) -> None:
    if requested_kv_quant is not None and _canonical_torch_dtype(requested_kv_quant) not in (
        "f16",
        "bf16",
        "f32",
    ):
        raise ActuatorRefusal(
            f"TorchAO does not support --kv-quant {requested_kv_quant!r}; use bf16 or f16.",
            code="compat_conflict",
            facts={"runtime": "torchao", "requested_kv_quant": str(requested_kv_quant)},
        )


def _require_torch_stack(
    runtime: str, *, kv_quant: str | None = None, has_adapter: bool = False
) -> None:
    del has_adapter
    missing = [pkg for pkg in ("torch", "transformers") if importlib.util.find_spec(pkg) is None]
    if missing:
        extra = "cuda" if runtime == "torchao" else "trl"
        raise ActuatorRefusal(
            (
                f"{_NOT_COMPARED}: {runtime} evaluation needs {', '.join(missing)}: "
                f"{install_command(extra)}"
            ),
            code="engine_missing",
            facts={"runtime": runtime, "missing": missing},
            remedies=({"command": install_command(extra)},),
        )
    if runtime == "torchao" and importlib.util.find_spec("torchao") is None:
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: TorchAO evaluation needs torchao: {install_command('cuda')}",
            code="engine_missing",
            facts={"runtime": "torchao", "missing": ["torchao"]},
            remedies=({"command": install_command("cuda")},),
        )
    if runtime == "vllm":
        has_ct = importlib.util.find_spec("compressed_tensors") is not None
        has_vllm = importlib.util.find_spec("vllm") is not None
        if kv_quant == "fp8" and not has_vllm:
            raise ActuatorRefusal(
                f"{_NOT_COMPARED}: FP8 KV cache requires vLLM: {install_command('vllm')}",
                code="engine_missing",
                facts={"runtime": "vllm", "kv_quant": "fp8", "missing": ["vllm"]},
                remedies=({"command": install_command("vllm")},),
            )
        if not has_ct and not has_vllm:
            raise ActuatorRefusal(
                (
                    f"{_NOT_COMPARED}: vLLM evaluation needs compressed-tensors or vLLM: "
                    f"{install_command('vllm')}"
                ),
                code="engine_missing",
                facts={"runtime": "vllm", "missing": ["compressed_tensors", "vllm"]},
                remedies=({"command": install_command("vllm")},),
            )


def _release_torch_cuda(torch_mod: Any) -> None:
    gc.collect()
    if torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
        if hasattr(torch_mod.cuda, "ipc_collect"):
            torch_mod.cuda.ipc_collect()


def _load_hf_causal_lm(model_path: Path, torch_mod: Any, transformers_mod: Any) -> Any:
    from actuator.adapters.loading import _original_kernels

    _original_kernels()
    kwargs: dict[str, Any] = {
        "low_cpu_mem_usage": True,
        **({"device_map": "auto"} if torch_mod.cuda.is_available() else {}),
    }
    try:
        model = transformers_mod.AutoModelForCausalLM.from_pretrained(
            str(model_path), dtype="auto", use_kernels=False, **kwargs
        )
    except TypeError:
        try:
            model = transformers_mod.AutoModelForCausalLM.from_pretrained(
                str(model_path), dtype="auto", **kwargs
            )
        except TypeError:
            model = transformers_mod.AutoModelForCausalLM.from_pretrained(
                str(model_path), torch_dtype="auto", **kwargs
            )
    model.eval()
    return model


def _attach_online_transforms(model: Any, model_path: Path) -> str | None:
    try:
        cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    raw = (cfg.get("quantization_config") or {}).get("transform_config")
    if not isinstance(raw, Mapping) or not raw.get("config_groups"):
        return None
    try:
        from compressed_tensors.transform import TransformConfig, apply_transform_config
        from safetensors import safe_open
    except ImportError as exc:
        raise ActuatorRefusal(
            (
                f"{_NOT_COMPARED}: {model_path.name} uses online input rotations ({exc}): "
                f"{install_command('vllm')}"
            ),
            code="engine_missing",
            facts={"runtime": "vllm", "missing": ["compressed_tensors.transform"]},
            remedies=({"command": install_command("vllm")},),
        ) from exc
    config = TransformConfig.model_validate(dict(raw))
    attached: set[str] = set()
    for group, scheme in config.config_groups.items():
        scheme.apply = [arg for arg in scheme.apply if arg.is_online()]
        attached.update(
            f"{group}_{getattr(arg.location, 'value', arg.location)}" for arg in scheme.apply
        )
    if not attached:
        return None
    apply_transform_config(model, config)
    state = model.state_dict()
    for file in sorted(model_path.glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as stream:
            for key in stream.keys():
                parts = key.rsplit(".", 2)
                if key in state and len(parts) == 3 and parts[1] in attached:
                    state[key].copy_(stream.get_tensor(key).to(state[key].dtype))
    return (
        f"{model_path.name} rotates inputs online ({', '.join(sorted(attached))}); attached "
        "via compressed-tensors"
    )


def _pattern_lookup(pattern: Mapping[str, Any], name: str, fallback: Any) -> Any:
    if name in pattern:
        return pattern[name]
    for pat_key, pat_val in pattern.items():
        pk = str(pat_key)
        if not pk:
            continue
        if name == pk or name.endswith(f".{pk}"):
            return pat_val
        try:
            if re.fullmatch(rf"(?:.*\.)?(?:{pk})", name):
                return pat_val
        except re.error:
            continue
    return fallback


def _attach_inference_lora_hooks(
    model: Any, adapter_path: Path, torch_mod: Any
) -> tuple[list[Any], list[Any]]:
    from safetensors.torch import load_file

    f_mod = torch_mod.nn.functional
    cfg = json.loads((adapter_path / "adapter_config.json").read_text(encoding="utf-8"))
    if (
        (cfg.get("peft_type") and str(cfg["peft_type"]).upper() != "LORA")
        or cfg.get("use_dora")
        or cfg.get("lora_bias")
        or (cfg.get("bias") not in (None, "none"))
        or cfg.get("fan_in_fan_out")
        or cfg.get("modules_to_save")
    ):
        raise ActuatorRefusal(
            (
                f"{_NOT_COMPARED}: adapter at {adapter_path} uses unsupported PEFT features "
                "for quantized hook evaluation."
            ),
            code="compat_conflict",
            facts={"adapter_path": str(adapter_path)},
        )
    raw_r = cfg.get("r")
    raw_a = cfg.get("lora_alpha")
    if raw_r is not None and (isinstance(raw_r, bool) or not isinstance(raw_r, int) or raw_r <= 0):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter at {adapter_path} declares invalid rank r={raw_r!r}.",
            code="compat_conflict",
            facts={"adapter_path": str(adapter_path), "r": raw_r},
        )
    default_r = 64 if raw_r is None else int(raw_r)
    if raw_a is not None and (
        isinstance(raw_a, bool)
        or not isinstance(raw_a, (int, float))
        or not math.isfinite(float(raw_a))
    ):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter at {adapter_path} declares invalid lora_alpha={raw_a!r}.",
            code="compat_conflict",
            facts={"adapter_path": str(adapter_path), "lora_alpha": raw_a},
        )
    default_alpha = float(default_r) if raw_a is None else float(raw_a)
    use_rslora = bool(cfg.get("use_rslora", False))
    r_pat = cfg.get("rank_pattern") if isinstance(cfg.get("rank_pattern"), Mapping) else {}
    a_pat = cfg.get("alpha_pattern") if isinstance(cfg.get("alpha_pattern"), Mapping) else {}

    pairs: dict[str, dict[str, Any]] = {}
    seen_lbl: str | None = None
    key_re = re.compile(r"^(?:base_model\.model\.)?(.+)\.(lora_A|lora_B)(?:\.([^.]+))?\.weight$")
    for wf in sorted(adapter_path.glob("*.safetensors")):
        for key, tensor in load_file(str(wf), device="cpu").items():
            m = key_re.match(key)
            if m is None:
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: unrecognized adapter tensor key {key!r} in {wf.name}.",
                    code="compat_conflict",
                )
            mod_name = m.group(1)
            part = m.group(2)
            lbl = m.group(3) or ""
            if seen_lbl is not None and lbl != seen_lbl:
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: adapter mixes multiple adapter names.",
                    code="compat_conflict",
                )
            seen_lbl = lbl
            slot = pairs.setdefault(mod_name, {})
            if part in slot:
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: duplicate adapter tensor {part} for {mod_name}.",
                    code="compat_conflict",
                )
            slot[part] = tensor
    named_mods = dict(model.named_modules())
    if not pairs or any(
        "lora_A" not in s or "lora_B" not in s or m not in named_mods for m, s in pairs.items()
    ):
        raise ActuatorRefusal(
            f"{_NOT_COMPARED}: adapter at {adapter_path} has missing/unpaired target modules.",
            code="compat_conflict",
        )

    handles = []
    held = []
    try:
        for mod_name, slot in pairs.items():
            mod = named_mods[mod_name]
            a_cpu = slot["lora_A"]
            b_cpu = slot["lora_B"]
            r_raw = _pattern_lookup(r_pat, mod_name, default_r)
            a_raw = _pattern_lookup(a_pat, mod_name, default_alpha)
            if isinstance(r_raw, bool) or not isinstance(r_raw, int) or r_raw <= 0:
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: invalid LoRA rank {r_raw!r} on {mod_name}.",
                    code="compat_conflict",
                    facts={"adapter_path": str(adapter_path), "module": mod_name},
                )
            if (
                isinstance(a_raw, bool)
                or not isinstance(a_raw, (int, float))
                or not math.isfinite(float(a_raw))
            ):
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: invalid LoRA alpha {a_raw!r} on {mod_name}.",
                    code="compat_conflict",
                    facts={"adapter_path": str(adapter_path), "module": mod_name},
                )
            r_eff = int(r_raw)
            a_eff = float(a_raw)
            if (
                a_cpu.ndim != 2
                or b_cpu.ndim != 2
                or a_cpu.shape[0] != b_cpu.shape[1]
                or int(a_cpu.shape[0]) != r_eff
            ):
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: adapter shape/rank mismatch on {mod_name}.",
                    code="compat_conflict",
                    facts={"adapter_path": str(adapter_path), "module": mod_name, "r": r_eff},
                )
            mod_in = getattr(mod, "in_features", None)
            mod_out = getattr(mod, "out_features", None)
            if (isinstance(mod_in, int) and int(a_cpu.shape[1]) != mod_in) or (
                isinstance(mod_out, int) and int(b_cpu.shape[0]) != mod_out
            ):
                raise ActuatorRefusal(
                    f"{_NOT_COMPARED}: adapter feature dimension mismatch on {mod_name}.",
                    code="compat_conflict",
                    facts={"adapter_path": str(adapter_path), "module": mod_name},
                )
            scale = a_eff / math.sqrt(r_eff) if use_rslora else a_eff / float(r_eff)
            dev = next(
                (
                    p.device
                    for p in mod.parameters(recurse=False)
                    if getattr(p.device, "type", None) != "meta"
                ),
                None,
            ) or next(
                (
                    b.device
                    for b in mod.buffers(recurse=False)
                    if getattr(b.device, "type", None) != "meta"
                ),
                torch_mod.device("cpu"),
            )
            a_d = a_cpu.to(device=dev)
            b_d = b_cpu.to(device=dev, dtype=a_cpu.dtype)
            held.extend((a_d, b_d))

            def _mk(at: Any, bt: Any, sv: float) -> Any:
                def _hk(_m: Any, inputs: tuple[Any, ...], out: Any) -> Any:
                    x = inputs[0]
                    au = at if at.device == x.device else at.to(device=x.device)
                    bu = bt if bt.device == x.device else bt.to(device=x.device)
                    d = f_mod.linear(f_mod.linear(x.to(dtype=au.dtype), au), bu) * sv
                    return (
                        (out[0] + d.to(dtype=out[0].dtype), *out[1:])
                        if isinstance(out, tuple)
                        else (out + d.to(dtype=out.dtype))
                    )

                return _hk

            handles.append(mod.register_forward_hook(_mk(a_d, b_d, scale)))
    except BaseException:
        for h in handles:
            h.remove()
        held.clear()
        raise
    return handles, held


class _TTFTStreamer:
    def __init__(self, torch_mod: Any) -> None:
        self._torch = torch_mod
        self._calls = 0
        self.t_first = None

    def put(self, _value: Any) -> None:
        self._calls += 1
        if self._calls == 2 and self.t_first is None:
            if self._torch.cuda.is_available():
                self._torch.cuda.synchronize()
            self.t_first = time.perf_counter()

    def end(self) -> None:
        return


class TorchEvalSession:
    """Single-load HF CausalLM session supporting KLD, greedy rollouts, long-context, and agent eval."""

    def __init__(
        self,
        model_path: Path,
        *,
        runtime: str,
        tokenizer: Any = None,
        kv_quant: str | int | None = None,
        adapter_path: Path | None = None,
    ) -> None:
        self.model_path = model_path
        self.runtime = runtime
        self.kv_quant = kv_quant
        self.adapter_path = adapter_path
        self.tokenizer = tokenizer
        self.model: Any = None
        self.device = self.observed_kv_dtype = self.rotated_note = self._torch = None
        self._handles: list[Any] = []
        self._held: list[Any] = []

    def __enter__(self) -> TorchEvalSession:
        if self.runtime == "torchao":
            _precheck_torchao_kv_request(self.kv_quant)
        _require_torch_stack(self.runtime, has_adapter=self.adapter_path is not None)
        import torch
        import transformers

        self._torch = torch
        if self.tokenizer is None:
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(str(self.model_path))
        self.model = _load_hf_causal_lm(self.model_path, torch, transformers)
        try:
            obs = _observed_model_dtype(self.model)
            self.observed_kv_dtype = (
                _validate_torchao_kv_quant(obs, self.kv_quant) if self.runtime == "torchao" else obs
            )
            if self.runtime == "vllm":
                self.rotated_note = _attach_online_transforms(self.model, self.model_path)
            if self.adapter_path is not None:
                if any(
                    getattr(m, "weight_packed", None) is not None
                    and getattr(m, "weight", None) is None
                    for m in self.model.modules()
                ):
                    self._handles, self._held = _attach_inference_lora_hooks(
                        self.model, self.adapter_path, torch
                    )
                else:
                    if importlib.util.find_spec("peft") is None:
                        raise ActuatorRefusal(
                            (
                                f"{_NOT_COMPARED}: adapter evaluation requires peft: "
                                f"{install_command('trl')}"
                            ),
                            code="engine_missing",
                            facts={"runtime": self.runtime, "missing": ["peft"]},
                            remedies=({"command": install_command("trl")},),
                        )
                    from peft import PeftModel

                    self.model = PeftModel.from_pretrained(
                        self.model, str(self.adapter_path), is_trainable=False
                    )
                    self.model.eval()
            try:
                self.device = next(self.model.parameters()).device
            except StopIteration:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            return self
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._held.clear()
        self.model = None
        if self._torch is not None:
            _release_torch_cuda(self._torch)

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _eos_and_pad(self) -> tuple[set[int], int | None]:
        eos: set[int] = set()
        for raw in (
            getattr(self.tokenizer, "eos_token_id", None),
            getattr(getattr(self.model, "generation_config", None), "eos_token_id", None),
        ):
            if isinstance(raw, int):
                eos.add(raw)
            elif isinstance(raw, (list, tuple, set)):
                eos.update(int(x) for x in raw if isinstance(x, int))
        pad = getattr(self.tokenizer, "pad_token_id", None)
        if pad is None and eos:
            pad = next(iter(eos))
        return eos, pad

    def score_reference_kld(
        self, tokenized_rows: Sequence[tuple[int, list[int]]], work: Path
    ) -> tuple[list[tuple[Path, list[int]]], float]:
        torch = self._torch
        F = self._torch.nn.functional
        saved = []
        nll_sum = 0.0
        for idx, ids in tokenized_rows:
            ids_t = out = logits = lp = tgt = shifted = None
            try:
                ids_t = torch.tensor([ids], dtype=torch.long, device=self.device)
                with torch.inference_mode():
                    out = self.model(input_ids=ids_t[:, :-1])
                    logits = out.logits[0].float()
                    if not bool(torch.isfinite(logits).all().item()):
                        raise ActuatorRefusal(
                            f"{_NOT_COMPARED}: non-finite reference logits on row {idx}.",
                            code="runtime_failed",
                        )
                    lp = F.log_softmax(logits, dim=-1)
                    tgt = ids_t[0, 1:].to(logits.device)
                    row_nll = float((-lp.gather(-1, tgt[:, None]).squeeze(-1)).sum().item())
                    if not math.isfinite(row_nll):
                        raise ActuatorRefusal(
                            f"{_NOT_COMPARED}: non-finite reference NLL on row {idx}.",
                            code="runtime_failed",
                        )
                    shifted = (
                        (logits - logits.max(dim=-1, keepdim=True).values).to(torch.float16).cpu()
                    )
                rf = work / f"ref_row_{idx:04d}.pt"
                torch.save(shifted, rf)
                nll_sum += row_nll
                saved.append((rf, list(ids)))
            finally:
                del ids_t, out, logits, lp, tgt, shifted
        return saved, nll_sum

    def score_quantized_kld(
        self, saved_rows: Sequence[tuple[Path, list[int]]], *, speed: bool
    ) -> tuple[float, float, int, int, int, float]:
        torch = self._torch
        F = self._torch.nn.functional
        kld_s = nll_s = prefill_s = 0.0
        top1 = total = prefill_t = 0
        for idx, (rf, ids) in enumerate(saved_rows):
            ids_t = out = q_log = tgt = ref_sh = ref_lp = q_lp = None
            try:
                ids_t = torch.tensor([ids], dtype=torch.long, device=self.device)
                if speed and torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    out = self.model(input_ids=ids_t[:, :-1])
                    q_log = out.logits[0].float()
                if speed and torch.cuda.is_available():
                    torch.cuda.synchronize()
                prefill_s += max(0.0, time.perf_counter() - t0)
                prefill_t += len(ids) - 1
                if not bool(torch.isfinite(q_log).all().item()):
                    raise ActuatorRefusal(
                        f"{_NOT_COMPARED}: non-finite quantized logits on row {idx}.",
                        code="runtime_failed",
                    )
                tgt = ids_t[0, 1:].to(q_log.device)
                ref_sh = torch.load(rf, map_location="cpu", weights_only=True).to(
                    device=q_log.device, dtype=torch.float32
                )
                with torch.inference_mode():
                    ref_lp = F.log_softmax(ref_sh, dim=-1)
                    q_lp = F.log_softmax(q_log, dim=-1)
                    rk = float((ref_lp.exp() * (ref_lp - q_lp)).sum().item())
                    rn = float((-q_lp.gather(-1, tgt[:, None]).squeeze(-1)).sum().item())
                    rt = int((ref_lp.argmax(dim=-1) == q_lp.argmax(dim=-1)).sum().item())
                if not (math.isfinite(rk) and math.isfinite(rn)):
                    raise ActuatorRefusal(
                        f"{_NOT_COMPARED}: non-finite KLD/NLL on row {idx}.", code="runtime_failed"
                    )
                kld_s = kld_s + rk
                nll_s = nll_s + rn
                top1 = top1 + rt
                total = total + len(ids) - 1
            finally:
                del ids_t, out, q_log, tgt, ref_sh, ref_lp, q_lp
                rf.unlink(missing_ok=True)
        return kld_s, nll_s, top1, total, prefill_t, prefill_s

    def chat_one(
        self,
        prompt: str | Sequence[Mapping[str, Any]],
        *,
        max_tokens: int,
        template_kwargs: Mapping[str, Any] | None = None,
        measure_ttft: bool = False,
    ) -> dict[str, Any]:
        torch = self._torch
        eos_ids, pad_id = self._eos_and_pad()
        rendered, templated = _render_rollout_prompt(
            self.tokenizer, prompt, template_kwargs=template_kwargs
        )
        enc = inp = mask = gen = None
        try:
            enc = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=not templated)
            inp = enc["input_ids"].to(self.device)
            mask = (
                enc["attention_mask"].to(self.device)
                if enc.get("attention_mask") is not None
                else None
            )
            plen = int(inp.shape[1])
            streamer = _TTFTStreamer(torch) if measure_ttft else None
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                gkw: dict[str, Any] = {
                    "input_ids": inp,
                    "attention_mask": mask,
                    "max_new_tokens": int(max_tokens),
                    "do_sample": False,
                    "use_cache": True,
                    "pad_token_id": pad_id,
                }
                if streamer is not None:
                    try:
                        gen = self.model.generate(**gkw, streamer=streamer)
                    except TypeError:
                        streamer.t_first = None
                        gen = self.model.generate(**gkw)
                else:
                    gen = self.model.generate(**gkw)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_end = time.perf_counter()
            raw_new = [int(t) for t in gen[0][plen:].tolist()]
        finally:
            del enc, inp, mask, gen
        elapsed = max(1e-6, t_end - t0)
        trimmed = []
        eos_hit = False
        for t in raw_new:
            if t in eos_ids:
                eos_hit = True
                break
            trimmed.append(t)
        p_tps = g_tps = None
        if streamer is not None and streamer.t_first is not None:
            p_tps = float(plen / max(1e-6, streamer.t_first - t0)) if plen > 0 else None
            dec = max(0.0, t_end - streamer.t_first)
            g_tps = float((len(raw_new) - 1) / dec) if (len(raw_new) >= 2 and dec > 1e-4) else None
        tot = plen + len(raw_new)
        return {
            "text": self.tokenizer.decode(trimmed, skip_special_tokens=True),
            "tokens": trimmed[: int(max_tokens)],
            "eos": eos_hit,
            "raw_count": len(raw_new),
            "elapsed": elapsed,
            "prompt_tok_s": p_tps,
            "gen_tok_s": g_tps,
            "end_to_end_tok_s": float(tot / elapsed) if tot > 0 else None,
            "prompt_tokens": plen,
            "completion_tokens": len(raw_new),
        }

    def greedy_rollouts(
        self,
        prompts: Sequence[str | Sequence[Mapping[str, Any]]],
        *,
        rollout_tokens: int,
        speed: bool = False,
        template_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[list[list[int]], list[str], list[bool], float | None]:
        seqs = []
        texts = []
        eos = []
        gt = 0
        gs = 0.0
        for p in prompts:
            r = self.chat_one(p, max_tokens=rollout_tokens, template_kwargs=template_kwargs)
            seqs.append(r["tokens"])
            texts.append(r["text"])
            eos.append(r["eos"])
            gt = gt + r["raw_count"]
            gs = gs + r["elapsed"]
        return seqs, texts, eos, (float(gt / gs) if (speed and gs > 0 and gt > 0) else None)


def _preflight_logit_cache_disk(work_dir: Path, *, total_tokens: int, vocab_size: int) -> None:
    if total_tokens <= 0 or vocab_size <= 0:
        return
    need = int(total_tokens) * int(vocab_size) * 2
    req = need + max(need // 4, min(need, 64 << 20))
    try:
        free = shutil.disk_usage(work_dir).free
    except OSError:
        return
    if req > free:
        raise ActuatorRefusal(
            (
                f"{_NOT_COMPARED}: caching float16 logits needs {req / (1 << 30):.2f} GiB in "
                f"{work_dir}, only {free / (1 << 30):.2f} GiB free."
            ),
            code="disk_full",
            facts={
                "dir": str(work_dir),
                "need_gib": round(req / (1 << 30), 2),
                "free_gib": round(free / (1 << 30), 2),
            },
        )


def _vocab_size_for_model(model_path: Path, tokenizer: Any = None) -> int:
    cp = model_path / "config.json"
    if cp.is_file():
        try:
            cfg = json.loads(cp.read_text(encoding="utf-8"))
            tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
            vs = tc.get("vocab_size") or cfg.get("vocab_size")
            if isinstance(vs, int) and vs > 0:
                return vs
        except (OSError, ValueError):
            cfg = {}
    if tokenizer is not None:
        vs = getattr(tokenizer, "vocab_size", None)
        if (isinstance(vs, int)) and (vs > 0):
            return vs
    return 131072
