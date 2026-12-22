"""vLLM and MOPD server command building, port/LoRA/tool-parser resolution, and GPU partitioning."""

from __future__ import annotations

import contextlib
import json
import math
import os
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.cli.launch.process import (
    SERVER_ENV,
    VLLM_HOST,
    VLLM_PORT,
    harness_list,
    has_harness,
)
from actuator.errors import ActuatorRefusal
from actuator.net.ssrf import SSRFError, is_loopback_host, validate_url_target
from actuator.runtime.vllm_server import (
    VLLM_SUPPORTED_MAX_LORA_RANKS,
    VllmLoraConfig,
    VllmServerConfig,
    build_vllm_serve_cmd,
    find_free_local_port,
    round_vllm_lora_rank,
)


def _validate_vllm_gpu_memory_utilization(recipe: Any) -> float | None:
    gpu_util = (getattr(recipe, "trainer_args", None) or {}).get("vllm_gpu_memory_utilization")
    if gpu_util is None:
        return None
    if (
        isinstance(gpu_util, bool)
        or not isinstance(gpu_util, (int, float))
        or not math.isfinite(gpu_util)
        or not (0.0 < float(gpu_util) <= 1.0)
    ):
        raise ActuatorRefusal(
            (
                "trainer_args.vllm_gpu_memory_utilization must be a finite number in (0, 1], "
                f"got {gpu_util!r}. Nothing was run."
            )
        )
    return float(gpu_util)


def allocate_ephemeral_loopback_port() -> int:
    """Allocate an ephemeral free TCP port bound strictly to loopback ``127.0.0.1``."""
    return find_free_local_port(VLLM_HOST)


def _round_vllm_lora_rank(rank: int) -> int:
    target = max(8, int(rank))
    if target > VLLM_SUPPORTED_MAX_LORA_RANKS[-1]:
        return VLLM_SUPPORTED_MAX_LORA_RANKS[-1]
    return round_vllm_lora_rank(target)


def _generates_with_vllm(recipe: Any) -> bool:
    settings = recipe.trainer_settings
    kind = recipe.transform.kind
    if kind == "mopd":
        return True
    on_policy = kind == "distill" and bool(settings.distill_on_policy)
    return (kind in ("grpo", "sdpo") or on_policy) and bool(settings.use_vllm)


def _mopd_managed_teachers(recipe: Any) -> dict[str, str]:
    transform = getattr(recipe, "transform", None)
    if getattr(transform, "teacher_server_urls", None):
        return {}
    t_models = getattr(transform, "teacher_models", None)
    if t_models:
        return {str(k): str(v) for k, v in dict(t_models).items()}
    t_single = getattr(transform, "teacher_model", None)
    if t_single:
        return {"default": str(t_single)}
    return {}


def _serves(recipe: Any) -> bool:
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    external_url = str(trainer_args.get("vllm_server_base_url") or "").strip()
    if getattr(getattr(recipe, "transform", None), "kind", None) == "mopd":
        if SERVER_ENV in os.environ:
            return False
        if external_url:
            if _mopd_managed_teachers(recipe):
                raise ActuatorRefusal(
                    "MOPD specifies an external student vLLM server (trainer_args.vllm_server_base_url) "
                    "together with transform.teacher_models / transform.teacher_model, but no "
                    "transform.teacher_server_urls. Supply transform.teacher_server_urls pointing to your "
                    "running teacher vLLM server(s), or omit trainer_args.vllm_server_base_url so Actuator "
                    "launches managed student and teacher servers together. Nothing was run."
                )
            return False
        return True
    from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server

    return (
        _generates_with_vllm(recipe)
        and is_dedicated_vllm_server(recipe.trainer_settings.vllm_mode, use_vllm=True)
        and SERVER_ENV not in os.environ
        and not external_url
    )


def _uses_sleep_wake_1gpu(recipe: Any, cards: list[tuple[str, int | None]], gpus: int) -> bool:
    if not (has_harness(recipe) and _generates_with_vllm(recipe)):
        return False
    if (getattr(recipe, "trainer_args", None) or {}).get("vllm_server_base_url"):
        return False
    transform = getattr(recipe, "transform", None)
    exec_mode = (
        str(
            getattr(transform, "execution_mode", None)
            or getattr(recipe, "execution_mode", None)
            or ""
        )
        .strip()
        .lower()
    )
    if exec_mode == "sleep_wake_1gpu":
        return True
    if exec_mode == "shared_vllm_async":
        return False
    return gpus == 1 and len(cards) <= 1


def _resolve_vllm_port(
    recipe: Any,
    vllm_port: int | str | None = None,
    *,
    enable_lora: bool = False,
    enable_sleep_mode: bool = False,
) -> int:
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    settings = getattr(recipe, "trainer_settings", None)
    raw = (
        vllm_port
        if vllm_port is not None
        else (
            trainer_args.get("vllm_port")
            if trainer_args.get("vllm_port") is not None
            else (
                trainer_args.get("vllm_server_port")
                if trainer_args.get("vllm_server_port") is not None
                else getattr(settings, "vllm_port", None)
            )
        )
    )
    if isinstance(raw, bool):
        raise ActuatorRefusal(
            f"vLLM port must be an integer (0..65535) or 'auto', got {raw!r}. Nothing was run."
        )
    if raw is None:
        return (
            allocate_ephemeral_loopback_port()
            if (enable_lora or enable_sleep_mode or has_harness(recipe))
            else VLLM_PORT
        )
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        if cleaned in ("", "auto", "0"):
            return allocate_ephemeral_loopback_port()
        try:
            parsed = int(cleaned)
        except ValueError as exc:
            raise ActuatorRefusal(
                f"vLLM port must be an integer (0..65535) or 'auto', got {raw!r}. Nothing was run."
            ) from exc
    else:
        parsed = int(raw)
    if parsed == 0:
        return allocate_ephemeral_loopback_port()
    if not (1 <= parsed <= 65535):
        raise ActuatorRefusal(
            f"vLLM port must be between 1 and 65535 (or 0/'auto'), got {parsed}. Nothing was run."
        )
    return parsed


def _extract_chat_template_text(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        return "\n".join(
            item["template"]
            for item in raw
            if isinstance(item, Mapping) and isinstance(item.get("template"), str)
        )
    return ""


def _read_cached_chat_template(repo: str, revision: str | None) -> str:
    local_dir = Path(repo).expanduser()
    if local_dir.is_dir():
        jp = local_dir / "chat_template.jinja"
        if jp.is_file():
            with contextlib.suppress(OSError, UnicodeDecodeError):
                txt = jp.read_text(encoding="utf-8")
                if txt.strip():
                    return txt
        tp = local_dir / "tokenizer_config.json"
        if tp.is_file():
            with contextlib.suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
                loaded = json.loads(tp.read_text(encoding="utf-8"))
                if isinstance(loaded, Mapping):
                    ext = _extract_chat_template_text(loaded.get("chat_template"))
                    if ext.strip():
                        return ext
        return ""
    with contextlib.suppress(ImportError, OSError, ValueError):
        from huggingface_hub import try_to_load_from_cache

        for fname, is_json in (("chat_template.jinja", False), ("tokenizer_config.json", True)):
            cached = try_to_load_from_cache(repo, fname, revision=revision)
            if isinstance(cached, (str, Path)):
                p = Path(cached)
                if p.is_file():
                    raw = p.read_text(encoding="utf-8")
                    txt = (
                        _extract_chat_template_text(json.loads(raw).get("chat_template"))
                        if is_json
                        else raw
                    )
                    if txt.strip():
                        return txt
    return ""


def _resolve_vllm_tool_call_parser(
    repo: str,
    revision: str | None,
    trainer_args: Mapping[str, Any],
    *,
    enable_auto_tool_choice: bool,
) -> str | None:
    explicit = trainer_args.get("vllm_tool_call_parser")
    if explicit is not None:
        if explicit is False:
            return None
        if not isinstance(explicit, bool):
            cleaned = str(explicit).strip()
            return None if cleaned.lower() in ("", "none", "off", "false") else cleaned
    elif not enable_auto_tool_choice:
        return None
    template = _read_cached_chat_template(repo, revision)
    if "<function=" in template and "<parameter=" in template:
        return "qwen3_xml" if "<tool_call>" in template else "qwen3_coder"
    if "<tool_call>" in template and "</tool_call>" in template:
        return "hermes"
    if "<|python_tag|>" in template:
        return "llama3_json"
    if "[TOOL_CALLS]" in template:
        return "mistral"
    if "<\uff5ctool\u2581calls\u2581begin\uff5c>" in template:
        return "deepseek_v3"
    return "hermes"


def _resolve_lora_config(
    recipe: Any, *, use_lora: bool, max_loras: int | None, max_lora_rank: int | None
) -> tuple[VllmLoraConfig | None, str | None, bool]:
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    if use_lora:
        raw_rank = max_lora_rank if max_lora_rank is not None else trainer_args.get("max_lora_rank")
        if raw_rank is None:
            lora_cfg = getattr(recipe, "lora", None)
            rank_pattern = (
                (getattr(recipe, "lora_args", None) or {}).get("rank_pattern")
                if isinstance(getattr(recipe, "lora_args", None), dict)
                else None
            )
            p_ranks = (
                [int(v) for v in rank_pattern.values()]
                if isinstance(rank_pattern, dict) and rank_pattern
                else []
            )
            adapter_rank = max(
                [int(getattr(lora_cfg, "r", 16) or 16), *p_ranks] if lora_cfg is not None else [32]
            )
            resolved_rank = _round_vllm_lora_rank(max(32, adapter_rank))
        else:
            resolved_rank = _round_vllm_lora_rank(int(raw_rank))
        raw_max = max_loras if max_loras is not None else trainer_args.get("max_loras")
        resolved_max = (
            max(1, int(raw_max))
            if raw_max is not None
            else max(
                6,
                (int(trainer_args.get("max_staleness", 4) or 4) + 2)
                * max(1, len(harness_list(recipe))),
            )
        )
        return (
            VllmLoraConfig(
                enable=True,
                max_lora_rank=resolved_rank,
                max_loras=resolved_max,
                allow_runtime_updating=True,
            ),
            None,
            True,
        )
    if getattr(getattr(recipe, "trainer_settings", None), "vllm_sync", None) == "adapter":
        from actuator.recipes.schema import VLLM_ADAPTER_SLOTS, vllm_lora_rank

        return (
            VllmLoraConfig(
                enable=True,
                max_lora_rank=vllm_lora_rank(recipe.lora.r),
                max_loras=VLLM_ADAPTER_SLOTS,
                allow_runtime_updating=True,
            ),
            "nccl",
            True,
        )
    return None, "nccl", False


def build_vllm_server_command(
    recipe: Any,
    *,
    vllm_port: int | str | None = None,
    enable_lora: bool | None = None,
    max_loras: int | None = None,
    max_lora_rank: int | None = None,
    enable_sleep_mode: bool = False,
    enable_auto_tool_choice: bool | None = None,
    host: str = VLLM_HOST,
) -> tuple[list[str], dict[str, str], str]:
    """Build loopback-only ``vllm serve`` command, env overrides, and base URL via ``actuator.runtime.vllm_server``."""
    from actuator.recipes.hardware import SERVER_VLLM_SHARE
    from actuator.recipes.schema import hub_source

    bind_host = str(host).strip()
    if not is_loopback_host(bind_host, strict=True):
        raise ActuatorRefusal(
            (
                f"vLLM server must bind strictly to loopback ({VLLM_HOST}), refused host "
                f"{host!r}. Nothing was run."
            )
        )
    if bind_host.lower() == "localhost":
        bind_host = VLLM_HOST
    gpu_util = _validate_vllm_gpu_memory_utilization(recipe)
    use_lora = bool(enable_lora) if enable_lora is not None else has_harness(recipe)
    resolved_port = _resolve_vllm_port(
        recipe, vllm_port, enable_lora=use_lora, enable_sleep_mode=enable_sleep_mode
    )
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    repo, revision = hub_source(recipe.model)
    lora_cfg, weight_transfer, _ = _resolve_lora_config(
        recipe, use_lora=use_lora, max_loras=max_loras, max_lora_rank=max_lora_rank
    )

    num_gens = max(1, int(trainer_args.get("num_generations") or 8))
    settings = getattr(recipe, "trainer_settings", None)
    raw_bs = getattr(settings, "per_device_train_batch_size", None)
    if raw_bs is None:
        raw_bs = getattr(getattr(recipe, "training", None), "per_device_train_batch_size", None)
    max_num_seqs = min(128, max(32, max(1, int(raw_bs or 1)) * num_gens * 4))
    length = trainer_args.get("vllm_max_model_length")
    tool_parser = _resolve_vllm_tool_call_parser(
        repo,
        revision,
        trainer_args,
        enable_auto_tool_choice=bool(enable_auto_tool_choice)
        if enable_auto_tool_choice is not None
        else bool(harness_list(recipe)),
    )
    cfg = VllmServerConfig(
        model=repo,
        host=bind_host,
        port=resolved_port,
        entrypoint="cli_serve",
        revision=revision,
        gpu_memory_utilization=SERVER_VLLM_SHARE if gpu_util is None else gpu_util,
        max_model_len=-1 if length is None else int(length),
        max_num_seqs=max_num_seqs,
        enable_sleep_mode=enable_sleep_mode,
        logprobs_mode="processed_logprobs",
        max_logprobs=-1,
        weight_transfer_backend=weight_transfer,
        lora=lora_cfg,
        tool_call_parser=tool_parser,
        env={"VLLM_SERVER_DEV_MODE": "1"},
    )
    return build_vllm_serve_cmd(cfg)


def _replace_cli_flag(command: list[str], flag: str, value: str) -> list[str]:
    out = list(command)
    try:
        idx = out.index(flag)
    except ValueError:
        return [*out, flag, value]
    if idx + 1 < len(out):
        out[idx + 1] = value
    else:
        out.append(value)
    return out


def _mopd_student_max_model_len(recipe: Any) -> int:
    explicit = (getattr(recipe, "trainer_args", None) or {}).get("vllm_max_model_length")
    if explicit is not None:
        try:
            return max(64, int(explicit))
        except (TypeError, ValueError):
            pass
    raw = getattr(getattr(recipe, "trainer_settings", None), "max_length", None)
    try:
        completion_len = int(raw) if raw is not None else 1024
    except (TypeError, ValueError):
        completion_len = 1024
    return max(4096, max(64, completion_len) * 2)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Any:
        raise ActuatorRefusal(
            (
                f"External MOPD teacher server {req.full_url!r} attempted an HTTP {code} "
                f"redirect to {newurl!r}; redirects are refused for teacher server probes. "
                "Nothing was trained."
            )
        )


def _validate_teacher_probe_url(root: str) -> None:
    """Validate external MOPD teacher URL via canonical ``actuator.net.ssrf`` (allows loopback/private LAN, blocks metadata/link-local)."""
    try:
        validate_url_target(
            root,
            allow_loopback=True,
            allow_private=True,
            allowed_schemes=("http", "https"),
            resolve_dns=True,
        )
    except SSRFError as exc:
        raise ActuatorRefusal(
            f"External MOPD teacher server URL {root!r} refused: {exc} Nothing was trained."
        ) from None


def probe_teacher_server_url(url: str, *, student_max_model_len: int, timeout: float = 5.0) -> int:
    """Verify an external MOPD teacher vLLM server is reachable and has ``max_model_len > student``."""
    root = str(url).strip().rstrip("/")
    _validate_teacher_probe_url(root)
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(f"{root}/health", timeout=timeout) as resp:
            if resp.status != 200:
                raise ActuatorRefusal(
                    (
                        f"External MOPD teacher server {root!r} returned HTTP {resp.status} "
                        "on /health. Start the teacher vLLM server before running MOPD. "
                        "Nothing was trained."
                    )
                )
    except ActuatorRefusal:
        raise
    except OSError as exc:
        raise ActuatorRefusal(
            (
                f"External MOPD teacher server {root!r} is unreachable ({exc}). Start the "
                "teacher vLLM server or omit transform.teacher_server_urls so Actuator "
                "launches managed teacher server(s). Nothing was trained."
            )
        ) from None
    try:
        with opener.open(f"{root}/v1/models", timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
    except ActuatorRefusal:
        raise
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            (
                f"External MOPD teacher server {root!r} failed on GET /v1/models ({exc}). "
                "Nothing was trained."
            )
        ) from None

    models_data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(models_data, list) or not models_data:
        raise ActuatorRefusal(
            (
                f"External MOPD teacher server {root!r} returned an empty or invalid 'data' "
                "list on GET /v1/models. Start the teacher vLLM server with a served model "
                "before running MOPD. Nothing was trained."
            )
        )
    found_max: int | None = None
    for entry in models_data:
        if isinstance(entry, dict):
            raw_len = entry.get("max_model_len")
            if (isinstance(raw_len, int)) and (not isinstance(raw_len, bool)) and (raw_len > 0):
                found_max = raw_len if found_max is None else min(found_max, raw_len)
                if raw_len <= student_max_model_len:
                    raise ActuatorRefusal(
                        (
                            f"External MOPD teacher server {root!r} reports max_model_len="
                            f"{raw_len}, which must be strictly greater than the student's "
                            f"context length ({student_max_model_len}). Restart the teacher "
                            f"server with --max-model-len {student_max_model_len + 16} (or "
                            "higher). Nothing was trained."
                        )
                    )
    if found_max is None:
        raise ActuatorRefusal(
            (
                f"External MOPD teacher server {root!r} did not report a positive integer "
                "max_model_len in GET /v1/models; cannot verify teacher context exceeds "
                f"student ({student_max_model_len}). Nothing was trained."
            )
        )
    return found_max


def build_mopd_teacher_server_command(
    model_spec: str,
    *,
    port: int,
    student_max_model_len: int,
    gpu_memory_utilization: float,
    host: str = VLLM_HOST,
    max_model_len: int | None = None,
) -> tuple[list[str], dict[str, str], str]:
    from actuator.recipes.schema import hub_source

    bind_host = str(host).strip()
    if not is_loopback_host(bind_host, strict=True):
        raise ActuatorRefusal(
            (
                f"MOPD teacher vLLM server must bind strictly to loopback ({VLLM_HOST}), "
                f"refused host {host!r}. Nothing was run."
            )
        )
    if bind_host.lower() == "localhost":
        bind_host = VLLM_HOST
    teacher_max_len = (
        int(max_model_len)
        if (max_model_len is not None and int(max_model_len) > student_max_model_len)
        else (int(student_max_model_len) + 16)
    )
    repo, revision = hub_source(model_spec)
    return build_vllm_serve_cmd(
        VllmServerConfig(
            model=repo,
            host=bind_host,
            port=int(port),
            entrypoint="cli_serve",
            revision=revision,
            logprobs_mode="processed_logprobs",
            max_logprobs=-1,
            max_model_len=teacher_max_len,
            gpu_memory_utilization=round(float(gpu_memory_utilization), 3),
        )
    )


def build_mopd_student_server_command(
    recipe: Any,
    *,
    port: int,
    gpu_memory_utilization: float,
    max_model_len: int | None = None,
    host: str = VLLM_HOST,
) -> tuple[list[str], dict[str, str], str]:
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    lora_cfg = getattr(recipe, "lora", None)
    vllm_sync = getattr(getattr(recipe, "trainer_settings", None), "vllm_sync", None)
    is_lora_sync = lora_cfg is not None and vllm_sync != "merged"
    student_max_loras = (
        max(6, int(trainer_args.get("max_staleness", 4) or 4) + 2) if is_lora_sync else None
    )
    student_lora_rank: int | None = None
    if is_lora_sync:
        ranks = [int(getattr(lora_cfg, "r", 16) or 16)]
        lora_args = getattr(recipe, "lora_args", None)
        if isinstance(lora_args, Mapping):
            rp = lora_args.get("rank_pattern")
            if isinstance(rp, Mapping):
                for val in rp.values():
                    with contextlib.suppress(TypeError, ValueError):
                        ranks.append(int(val))
        transform = getattr(recipe, "transform", None)
        uni_adapters = getattr(transform, "uni_mopd_init_adapters", ()) or ()
        if uni_adapters:
            uni_method = (
                str(getattr(transform, "uni_mopd_merge_method", "svd") or "svd").strip().lower()
            )
            if (
                uni_method == "svd"
                and (ur := getattr(transform, "uni_mopd_target_rank", None)) is not None
            ):
                ranks.append(int(ur))
            elif uni_method == "cat":
                from actuator.doors.adapters import AdapterCompositionError, inspect_adapter

                cat_rank = 0
                for raw_path in uni_adapters:
                    adir = Path(str(raw_path)).expanduser()
                    if adir.exists():
                        with contextlib.suppress(AdapterCompositionError):
                            cat_rank += int(inspect_adapter(adir).r)
                if cat_rank > 0:
                    ranks.append(cat_rank)
        effective_rank = max(ranks)
        if effective_rank > VLLM_SUPPORTED_MAX_LORA_RANKS[-1]:
            raise ActuatorRefusal(
                (
                    f"Effective MOPD LoRA rank ({effective_rank}) exceeds vLLM's maximum "
                    f"--max-lora-rank ({VLLM_SUPPORTED_MAX_LORA_RANKS[-1]}). Lower lora.r / "
                    "rank_pattern / uni_mopd_target_rank, or set training.vllm_sync: merged. "
                    "Nothing was run."
                )
            )
        student_lora_rank = _round_vllm_lora_rank(effective_rank)
    command, env_overrides, url = build_vllm_server_command(
        recipe,
        vllm_port=int(port),
        enable_lora=is_lora_sync,
        max_loras=student_max_loras,
        max_lora_rank=student_lora_rank,
        enable_sleep_mode=False,
        enable_auto_tool_choice=False,
        host=host,
    )
    command = _replace_cli_flag(
        command, "--gpu-memory-utilization", str(round(float(gpu_memory_utilization), 3))
    )
    if max_model_len is not None:
        command = _replace_cli_flag(command, "--max-model-len", str(int(max_model_len)))
    env_overrides["VLLM_SERVER_DEV_MODE"] = "1"
    if is_lora_sync:
        env_overrides["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    return command, env_overrides, url


def plan_mopd_gpu_partition(
    cards: Sequence[tuple[str, int | None]],
    *,
    trainer_gpus: int = 1,
    teacher_ids: Sequence[str] = (),
    shared_gpu_budget: float = 0.85,
    dedicated_gpu_util: float | None = None,
) -> dict[str, Any]:
    from actuator.recipes.hardware import SERVER_VLLM_SHARE

    card_list = list(cards)
    if len(card_list) < 2:
        raise ActuatorRefusal(
            f"MOPD requires at least 2 NVIDIA CUDA GPUs, found {len(card_list)}. Nothing was run."
        )
    ded_util = round(
        float(dedicated_gpu_util if dedicated_gpu_util is not None else SERVER_VLLM_SHARE), 3
    )
    teachers = list(teacher_ids)
    n_teachers = len(teachers)
    t_count = 1 if len(card_list) == 2 else max(1, min(int(trainer_gpus), len(card_list) - 1))
    train_cards = card_list[:t_count]
    serving_cards = [c for c, _ in card_list[t_count:]]
    if len(serving_cards) == 1:
        shared_util = (
            round(float(shared_gpu_budget) / (1 + n_teachers), 3) if n_teachers > 0 else ded_util
        )
        return {
            "train_cards": train_cards,
            "student_card": serving_cards[0],
            "student_gpu_util": shared_util,
            "teacher_cards": {tid: serving_cards[0] for tid in teachers},
            "teacher_gpu_utils": {tid: shared_util for tid in teachers},
        }
    student_card = serving_cards[0]
    teacher_pool = serving_cards[1:]
    teacher_cards: dict[str, str] = {}
    counts: dict[str, int] = {}
    for idx, tid in enumerate(teachers):
        c = teacher_pool[idx % len(teacher_pool)]
        teacher_cards[tid] = c
        counts[c] = counts.get(c, 0) + 1
    teacher_utils = {
        tid: (
            ded_util
            if counts[teacher_cards[tid]] == 1
            else round(float(shared_gpu_budget) / counts[teacher_cards[tid]], 3)
        )
        for tid in teachers
    }
    return {
        "train_cards": train_cards,
        "student_card": student_card,
        "student_gpu_util": ded_util,
        "teacher_cards": teacher_cards,
        "teacher_gpu_utils": teacher_utils,
    }
