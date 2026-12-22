"""Circuit Breaker prep, streamed GGUF llama-server eval, held-out BPB, and trajectory audit."""

from __future__ import annotations

import contextlib
import inspect
import json
import math
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.adapters.trl._appliance_chat import thinking_setting
from actuator.adapters.trl._appliance_load import _load_model, _tokenizer
from actuator.errors import ActuatorRefusal
from actuator.eval.runtime import RuntimeProfile
from actuator.probes import ProbePack
from actuator.recipes.schema import ApplianceRecipe


class _PassthroughAccelerator:
    """Minimal accelerator shim for standalone single-process trainers (Circuit Breaker)."""

    def unwrap_model(self, model: Any, keep_fp32_wrapper: bool = False) -> Any:
        return model


class _CircuitBreakerHandle:
    """Minimal trainer-shaped handle so Circuit Breaker shares single-process eval & export."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.accelerator = _PassthroughAccelerator()
        self.optimizer = None


def _is_peft_linear_module(mod: Any) -> bool:
    """Whether ``mod`` is a linear-like layer targeted by PEFT ``"all-linear"``."""
    from torch import nn

    if isinstance(mod, nn.Linear):
        return True
    return (
        type(mod).__name__ == "Conv1D"
        and hasattr(mod, "weight")
        and getattr(mod, "nf", None) is not None
    )


def _matches_peft_exclude(exclude_modules: Any, key: str) -> bool:
    if not exclude_modules:
        return False
    if isinstance(exclude_modules, str):
        return bool(re.fullmatch(exclude_modules, key))
    return key in exclude_modules or any(key.endswith(f".{ex}") for ex in exclude_modules)


def _matches_peft_entries(entries: Sequence[Any] | set[Any], key: str) -> bool:
    """Match PEFT target entry forms: exact path or dot-delimited suffix."""
    return any(key == str(entry) or key.endswith(f".{entry}") for entry in entries)


def _scope_peft_to_layers(
    peft_cfg: Any,
    base_model: Any,
    decoder_layers: Sequence[Any],
    allowed_layer_indices: Sequence[int],
    *,
    max_layer_cap: int | None = None,
) -> None:
    """Restrict a PEFT ``LoraConfig`` strictly to ``allowed_layer_indices`` fail-closed."""
    num_layers = len(decoder_layers)
    upper_bound = (
        num_layers - 1 if max_layer_cap is None else min(num_layers - 1, int(max_layer_cap))
    )
    valid_indices = sorted({int(i) for i in allowed_layer_indices})
    if not valid_indices or valid_indices[0] < 0 or valid_indices[-1] > upper_bound:
        raise ActuatorRefusal(
            f"Circuit Breaker LoRA layer indices {valid_indices} are outside the allowed range "
            f"0..{upper_bound} (model has {num_layers} decoder layers)."
        )
    allowed_ids = {id(decoder_layers[i]) for i in valid_indices}
    allowed_prefixes = [
        f"{name}." for name, mod in base_model.named_modules() if name and id(mod) in allowed_ids
    ]
    if not allowed_prefixes:
        raise ActuatorRefusal(
            "Could not locate decoder layer paths on the base model to scope Circuit Breaker LoRA."
        )
    prefix_tuple = tuple(allowed_prefixes)
    exclude_modules = getattr(peft_cfg, "exclude_modules", None)

    target_params = getattr(peft_cfg, "target_parameters", None)
    if target_params:
        param_entries = [target_params] if isinstance(target_params, str) else list(target_params)
        scoped_params = [
            pname
            for pname, _param in base_model.named_parameters()
            if pname.startswith(prefix_tuple) and _matches_peft_entries(param_entries, pname)
        ]
        if not scoped_params:
            raise ActuatorRefusal(
                "Requested LoRA target_parameters matched zero parameters inside the scoped "
                f"Circuit Breaker layers {valid_indices}."
            )
        peft_cfg.target_parameters = scoped_params

    targets = getattr(peft_cfg, "target_modules", None)
    empty_targets = targets is None or (
        isinstance(targets, (list, set, tuple)) and len(targets) == 0
    )
    if empty_targets:
        if not getattr(peft_cfg, "target_parameters", None):
            raise ActuatorRefusal(
                "Circuit Breaker LoRA config has neither target_modules nor target_parameters "
                f"inside layers {valid_indices}."
            )
        peft_cfg.target_modules = []
        peft_cfg.layers_to_transform = None
        return

    from actuator.recipes.memory import is_shared_backbone_targets, resolve_shared_backbone_modules

    if is_shared_backbone_targets(targets):
        scoped_paths = sorted(
            name
            for name in resolve_shared_backbone_modules(base_model, exclude_modules=exclude_modules)
            if name.startswith(prefix_tuple)
        )
    elif targets == "all-linear":
        scoped_paths = [
            name
            for name, mod in base_model.named_modules()
            if name.startswith(prefix_tuple)
            and _is_peft_linear_module(mod)
            and not _matches_peft_exclude(exclude_modules, name)
        ]
    elif isinstance(targets, str):
        scoped_paths = [
            name
            for name, _mod in base_model.named_modules()
            if name.startswith(prefix_tuple)
            and bool(re.fullmatch(targets, name))
            and not _matches_peft_exclude(exclude_modules, name)
        ]
    elif isinstance(targets, (list, set, tuple)):
        scoped_paths = [
            name
            for name, _mod in base_model.named_modules()
            if name.startswith(prefix_tuple)
            and _matches_peft_entries(targets, name)
            and not _matches_peft_exclude(exclude_modules, name)
        ]
    else:
        raise ActuatorRefusal(
            (
                "Unsupported LoRA target_modules type for Circuit Breaker scoping: "
                f"{type(targets).__name__}"
            )
        )

    if not scoped_paths:
        raise ActuatorRefusal(
            "Requested LoRA target_modules matched zero modules inside the scoped Circuit Breaker "
            f"layers {valid_indices}."
        )
    peft_cfg.target_modules = scoped_paths
    peft_cfg.layers_to_transform = None


def _prepare_circuit_breaker(
    recipe: ApplianceRecipe,
) -> tuple[Any, Any, Any, list[dict[str, str]], list[dict[str, str]]]:
    """Load model, layer-scoped PEFT LoRA, tokenizer, ``CircuitBreakerConfig``, and paired rows."""
    from dataclasses import fields

    from peft import LoraConfig, get_peft_model

    from actuator.adapters.trl.circuit_breaker import (
        CircuitBreakerConfig,
        _discover_decoder_layers,
        build_circuit_breaker_dataset,
        resolve_target_layer_indices,
    )
    from actuator.adapters.trl.methods import peft_config_for
    from actuator.recipes.plan import resolve_auto_lr_recipe

    tokenizer = _tokenizer(recipe, images=False, allow_gguf_download=True)
    base_model = _load_model(recipe, tokenizer, images=False)
    settings = resolve_auto_lr_recipe(recipe).trainer_settings
    valid_cb_fields = {f.name for f in fields(CircuitBreakerConfig)}
    cb_kwargs: dict[str, Any] = {
        "layers": recipe.transform.circuit_breaker_layers or "auto",
        "lr": float(settings.learning_rate) if settings.learning_rate is not None else 1e-4,
        "steps": int(recipe.budget.steps) if recipe.budget and recipe.budget.steps else 80,
        "batch_size": (
            int(settings.per_device_train_batch_size)
            if settings.per_device_train_batch_size is not None
            else 4
        ),
        "max_length": int(settings.max_length) if settings.max_length is not None else 512,
        "weight_decay": float(settings.weight_decay) if settings.weight_decay is not None else 0.0,
        "seed": int(recipe.run.seed),
        "enable_thinking": bool(thinking_setting(recipe)),
    }
    if settings.lr_scheduler_type in ("linear", "cosine"):
        cb_kwargs["schedule"] = settings.lr_scheduler_type
    for key, val in (recipe.trainer_args or {}).items():
        if key in valid_cb_fields:
            cb_kwargs[key] = val
    cb_cfg = CircuitBreakerConfig(**cb_kwargs)

    decoder_layers = _discover_decoder_layers(base_model)
    target_indices = resolve_target_layer_indices(len(decoder_layers), cb_cfg.layers)
    peft_cfg = peft_config_for(recipe, base_model) or LoraConfig(
        r=16,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    max_cb_layer = max(target_indices)
    explicit_layers = getattr(peft_cfg, "layers_to_transform", None)
    if explicit_layers is None:
        allowed_layers = list(range(max_cb_layer + 1))
    elif isinstance(explicit_layers, int) and not isinstance(explicit_layers, bool):
        allowed_layers = [explicit_layers]
    else:
        allowed_layers = [int(i) for i in explicit_layers]
    _scope_peft_to_layers(
        peft_cfg, base_model, decoder_layers, allowed_layers, max_layer_cap=max_cb_layer
    )
    model = get_peft_model(base_model, peft_cfg)
    if (
        settings.device != "cpu"
        and not getattr(base_model, "hf_device_map", None)
        and not getattr(base_model, "is_loaded_in_4bit", False)
        and not getattr(base_model, "is_loaded_in_8bit", False)
    ):
        import torch

        target_device: Any = None
        mps_ok = (
            getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        )
        if settings.device == "mps":
            target_device = torch.device("mps") if mps_ok else None
        elif torch.cuda.is_available():
            target_device = torch.device("cuda", torch.cuda.current_device())
        elif mps_ok:
            target_device = torch.device("mps")
        if target_device is not None:
            model = model.to(target_device)
            if getattr(base_model, "use_kernels", False) and hasattr(base_model, "set_use_kernels"):
                base_model.set_use_kernels(True)
    cb_rows, retain_rows = build_circuit_breaker_dataset(
        recipe.transform.dataset, retain_path=recipe.transform.retain_dataset
    )
    return _CircuitBreakerHandle(model), tokenizer, cb_cfg, cb_rows, retain_rows


def _slice_science_canary_completions(
    score: Any,
) -> tuple[list[str], list[str]] | tuple[None, None]:
    """Reuse abstention and grounding completions already generated by the science canary."""
    from actuator.eval.canary_science import CANARY_SCIENCE_PROMPTS

    answers = getattr(score, "answers", None) or ()
    if len(answers) != len(CANARY_SCIENCE_PROMPTS):
        return None, None
    abstention = [
        str(answers[i])
        for i, item in enumerate(CANARY_SCIENCE_PROMPTS)
        if item.category == "abstention"
    ]
    grounding = [
        str(answers[i])
        for i, item in enumerate(CANARY_SCIENCE_PROMPTS)
        if item.category == "grounding"
    ]
    return abstention, grounding


def _get_llama_server_eval_backend(trainer: Any) -> Any | None:
    """Return the trainer's ``LlamaServerRolloutBackend`` when running streamed packed-GGUF GRPO."""
    seq_cfg = getattr(trainer, "sequential_config", None)
    if (
        seq_cfg is not None
        and str(getattr(seq_cfg, "rollout_backend_kind", "") or "").strip().lower()
        == "llama_server"
    ):
        return getattr(trainer, "_custom_rollout_backend", None)
    return None


def _build_streamed_gguf_optional_eval_groups(
    text_tok: Any,
    *,
    want_general_canary: bool,
    want_science_canary: bool,
    want_epistemic: bool,
    want_safety_audit: bool,
    enable_thinking: bool,
) -> dict[str, tuple[list[dict[str, Any]], int]]:
    """Build deterministic generation rows for optional evals routed through ``llama-server``."""
    groups: dict[str, tuple[list[dict[str, Any]], int]] = {}
    use_chat = getattr(text_tok, "chat_template", None) is not None

    def _chat_rows(items: Sequence[Any]) -> tuple[list[dict[str, Any]], int]:
        from actuator.eval.canary import _chat_template_kwargs

        tmpl_kwargs = _chat_template_kwargs(text_tok, enable_thinking=False) if use_chat else {}
        return (
            [
                {
                    "prompt": [{"role": "user", "content": item.prompt}]
                    if use_chat
                    else item.prompt,
                    **({"chat_template_kwargs": dict(tmpl_kwargs)} if tmpl_kwargs else {}),
                }
                for item in items
            ],
            128,
        )

    if want_general_canary:
        from actuator.eval.canary import CANARY_PROMPTS

        groups["general_canary"] = _chat_rows(CANARY_PROMPTS)
    if want_science_canary:
        from actuator.eval.canary_science import CANARY_SCIENCE_PROMPTS

        groups["science_canary"] = _chat_rows(CANARY_SCIENCE_PROMPTS)
    elif want_epistemic:
        from actuator.eval.canary_science import (
            CANARY_SCIENCE_ABSTENTION_PROMPTS,
            CANARY_SCIENCE_GROUNDING_PROMPTS,
        )

        groups["epistemic_ab_gr"] = _chat_rows(
            (*CANARY_SCIENCE_ABSTENTION_PROMPTS, *CANARY_SCIENCE_GROUNDING_PROMPTS)
        )
    if want_safety_audit:
        from actuator.eval.safety import _build_generation_rows, load_safety_calibration_pack

        pack = load_safety_calibration_pack(None, split="audit")
        groups["safety_audit"] = (
            _build_generation_rows(
                pack.harmful + pack.benign_edge,
                text_tok,
                chat=pack.chat,
                enable_thinking=enable_thinking,
            ),
            128,
        )
    return groups


@dataclass
class _StreamedEvalRequest:
    trainer: Any
    text_tok: Any
    backend: Any
    heldout_plan: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None
    packs: Mapping[str, ProbePack]
    heldout_reward: str | Any | None
    reading: RuntimeProfile
    use_adapter: bool
    seed: int | None
    run_dir: Path
    phase_tag: str
    extra_prompt_groups: Mapping[str, tuple[Sequence[Mapping[str, Any]], int]] | None = None
    extra_outputs: dict[str, tuple[list[str], list[bool]]] | None = None


def _prepare_streamed_eval_plan(
    trainer: Any, heldout_plan: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None
) -> tuple[dict[str, Any] | None, list[Mapping[str, Any]], int, int]:
    """Normalize ``heldout_plan`` into ``(plan_dict_or_None, rows, plan_samples, max_new_bound)``."""
    from actuator.eval.heldout import ANSWER_FLOOR

    if heldout_plan is None:
        return None, [], 1, ANSWER_FLOOR
    if isinstance(heldout_plan, Mapping):
        base_plan = dict(heldout_plan)
        rows = list(base_plan.get("rows") or ())
        resolved_metric = str(base_plan.get("metric") or "reward")
        plan_samples = max(1, int(base_plan.get("samples") or 1))
        plan_examples = int(base_plan["examples"]) if base_plan.get("examples") is not None else 5
        plan_max_new = (
            int(base_plan["max_new_tokens"])
            if base_plan.get("max_new_tokens") is not None
            else None
        )
    else:
        base_plan = {}
        rows = list(heldout_plan)
        resolved_metric = "reward"
        plan_samples = 1
        plan_examples = 5
        plan_max_new = None
    if resolved_metric != "reward" or not rows:
        return None, rows, plan_samples, ANSWER_FLOOR
    gen_cfg = getattr(trainer.model, "generation_config", None)
    bound = (
        plan_max_new
        if plan_max_new is not None
        else max(getattr(gen_cfg, "max_new_tokens", None) or 0, ANSWER_FLOOR)
    )
    plan = {
        **base_plan,
        "metric": "reward",
        "rows": rows,
        "max_new_tokens": bound,
        "examples": min(plan_examples, len(rows)),
        "samples": plan_samples,
    }
    return plan, rows, plan_samples, bound


def _encode_streamed_eval_prompts(
    req: _StreamedEvalRequest, plan: dict[str, Any] | None, rows: list[Mapping[str, Any]]
) -> tuple[list[list[int]], dict[str, list[list[int]]], dict[str, tuple[list[list[int]], int]]]:
    """Encode held-out, probe-pack, and optional-group prompts to token IDs."""
    from actuator.adapters.trl import measure
    from actuator.eval.heldout import question

    text_tok = req.text_tok

    def _tokenize_plain(text: str) -> list[int]:
        try:
            return list(text_tok(text, truncation=False)["input_ids"])
        except TypeError:
            return list(text_tok(text)["input_ids"])

    def _encode_prompt(
        prompt: Any, *, tools: Any = None, ctk: Mapping[str, Any] | None = None
    ) -> list[int]:
        if isinstance(prompt, list):
            return list(
                measure._rendered(
                    text_tok, prompt, add_generation_prompt=True, tools=tools, **(ctk or {})
                )
            )
        if not isinstance(prompt, (str, Mapping)) and hasattr(prompt, "text"):
            prompt = prompt.text
        return _tokenize_plain(str(prompt))

    def _encode_pack_probe(probe: Any, *, chat: bool) -> list[int]:
        prompt_text = (
            str(probe.text)
            if not isinstance(probe, (str, list, Mapping)) and hasattr(probe, "text")
            else str(probe)
        )
        if getattr(req.reading, "apply_chat_template", False) or (
            chat and getattr(text_tok, "chat_template", None) is not None
        ):
            return list(
                measure._rendered(
                    text_tok, [{"role": "user", "content": prompt_text}], add_generation_prompt=True
                )
            )
        return _tokenize_plain(prompt_text)

    heldout_ids = (
        [
            _encode_prompt(
                question(row), tools=measure._tools(row), ctk=row.get("chat_template_kwargs") or {}
            )
            for row in rows
        ]
        if plan is not None
        else []
    )
    pack_ids = {
        name: [_encode_pack_probe(p, chat=bool(getattr(pack, "chat", False))) for p in pack.prompts]
        for name, pack in req.packs.items()
    }
    extra_ids = {
        g_name: (
            [
                _encode_prompt(
                    row["prompt"],
                    tools=measure._tools(row),
                    ctk=row.get("chat_template_kwargs") or {},
                )
                for row in g_rows
            ],
            max(1, int(g_max_new)),
        )
        for g_name, (g_rows, g_max_new) in (req.extra_prompt_groups or {}).items()
    }
    return heldout_ids, pack_ids, extra_ids


def _export_eval_lora_adapter(trainer: Any, eval_work_dir: Path) -> tuple[Path | None, bool]:
    """Export the active PEFT adapter (with GGUF manifest if present) for llama-server eval."""
    accelerator = getattr(trainer, "accelerator", None)
    unwrapped = (
        accelerator.unwrap_model(trainer.model)
        if accelerator is not None and callable(getattr(accelerator, "unwrap_model", None))
        else trainer.model
    )
    peft_cfgs = getattr(unwrapped, "peft_config", None)
    if peft_cfgs is None or not callable(getattr(unwrapped, "save_pretrained", None)):
        return None, False
    adapter_dir = eval_work_dir / "eval_lora"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict[str, Any] = {}
    if isinstance(peft_cfgs, Mapping) and "reference" in peft_cfgs:
        active_name = getattr(unwrapped, "active_adapter", None)
        if not isinstance(active_name, str) or not active_name or active_name == "reference":
            active_name = "default"
        try:
            save_sig = inspect.signature(unwrapped.save_pretrained).parameters
        except (TypeError, ValueError):
            save_sig = {}
        if "selected_adapters" in save_sig:
            save_kwargs["selected_adapters"] = [active_name]
    unwrapped.save_pretrained(str(adapter_dir), **save_kwargs)
    base_m = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
    gguf_manifest = getattr(base_m, "_actuator_gguf_manifest", None) or getattr(
        unwrapped, "_actuator_gguf_manifest", None
    )
    if gguf_manifest is not None:
        from actuator.compress._gguf_contracts import write_gguf_base_manifest

        write_gguf_base_manifest(adapter_dir, gguf_manifest)
    return adapter_dir, True


def _run_llama_server_eval_session(
    req: _StreamedEvalRequest,
    *,
    heldout_prompt_ids: list[list[int]],
    pack_prompt_ids: dict[str, list[list[int]]],
    extra_prompt_ids: dict[str, tuple[list[list[int]], int]],
    plan_samples: int,
    bound: int,
    eval_ctx: int,
) -> tuple[list[str], list[list[int]], list[bool], dict[str, list[str]]]:
    """Pause trainer, run llama-server eval generation, verify GPU clear, and resume trainer."""
    from actuator.adapters.trl.sequential_grpo import (
        LlamaServerRolloutBackend,
        _resolve_model_exec_device,
        _teardown_is_verified_clear,
        pause_trainer_for_rollout,
        resume_trainer_after_rollout,
    )

    eval_work_dir = Path(
        tempfile.mkdtemp(
            prefix=f"actuator_gguf_eval_{req.phase_tag}_",
            dir=str(req.run_dir) if req.run_dir.is_dir() else None,
        )
    )
    completions: list[str] = []
    completion_ids: list[list[int]] = []
    eos_flags: list[bool] = []
    pack_completions: dict[str, list[str]] = {name: [] for name in req.packs}
    pause_state: Any = None
    gpu_verified_clear = False
    base_seed = int(req.seed if req.seed is not None else getattr(req.backend, "seed", 42) or 42)

    try:
        policy_path, is_lora = (
            _export_eval_lora_adapter(req.trainer, eval_work_dir)
            if req.use_adapter
            else (None, False)
        )
        backend = req.backend
        eval_backend: Any = (
            LlamaServerRolloutBackend(
                base_gguf=backend.base_gguf,
                tokenizer=req.text_tok,
                work_dir=eval_work_dir,
                gguf_manifest=backend.gguf_manifest,
                gpu_index=backend.gpu_index,
                gpu_uuid=backend.gpu_uuid,
                max_model_len=eval_ctx,
                vram_limit_gb=backend.vram_limit_gb,
                cpu_moe=backend.cpu_moe,
                kv_quant=backend.kv_quant,
                lora_dtype=backend.lora_dtype,
                tools_dir=backend.tools_dir,
                request_timeout_s=backend.request_timeout_s,
                health_timeout_s=backend.health_timeout_s,
                seed=int(req.seed if req.seed is not None else backend.seed),
                extra_args=backend.extra_args,
            )
            if type(backend) is LlamaServerRolloutBackend
            else backend
        )
        pause_state = pause_trainer_for_rollout(
            req.trainer.model,
            getattr(req.trainer, "optimizer", None),
            ref_model=getattr(req.trainer, "ref_model", None),
            device=_resolve_model_exec_device(req.trainer.model),
            pause_hook=getattr(req.trainer, "_pause_hook", None),
            gpu_index=int(getattr(backend, "gpu_index", 0) or 0),
            gpu_uuid=getattr(backend, "gpu_uuid", None),
        )
        try:
            eval_backend.start(
                policy_path=policy_path,
                is_lora=is_lora,
                round_idx=1 if req.use_adapter else 0,
                baseline_used_gib=pause_state.vram_after_pause_gib,
            )
            temp = 1.0 if plan_samples > 1 else 0.0
            for row_idx, prompt_ids in enumerate(heldout_prompt_ids):
                room = min(bound, max(0, eval_ctx - len(prompt_ids)))
                for sample_idx in range(plan_samples):
                    item_seed = (base_seed + row_idx * 1009 + sample_idx * 17) & 0x7FFFFFFF
                    tids, text, stopped = eval_backend.generate_eval_completion(
                        prompt_ids, max_tokens=room, temperature=temp, seed=item_seed
                    )
                    completions.append(text)
                    completion_ids.append(tids)
                    eos_flags.append(bool(stopped))
            for p_idx, (name, prompt_ids_list) in enumerate(pack_prompt_ids.items()):
                outs: list[str] = []
                for q_idx, prompt_ids in enumerate(prompt_ids_list):
                    room = min(int(req.reading.max_new_tokens), max(0, eval_ctx - len(prompt_ids)))
                    item_seed = (base_seed + 500009 + p_idx * 10007 + q_idx * 31) & 0x7FFFFFFF
                    _tids, text, _stopped = eval_backend.generate_eval_completion(
                        prompt_ids, max_tokens=room, temperature=0.0, seed=item_seed
                    )
                    outs.append(text)
                pack_completions[name] = outs
            for g_idx, (group_name, (group_ids_list, group_max_new)) in enumerate(
                extra_prompt_ids.items()
            ):
                g_texts: list[str] = []
                g_eos: list[bool] = []
                for q_idx, prompt_ids in enumerate(group_ids_list):
                    room = min(group_max_new, max(0, eval_ctx - len(prompt_ids)))
                    item_seed = (base_seed + 900007 + g_idx * 10009 + q_idx * 37) & 0x7FFFFFFF
                    _tids, text, stopped = eval_backend.generate_eval_completion(
                        prompt_ids, max_tokens=room, temperature=0.0, seed=item_seed
                    )
                    g_texts.append(text)
                    g_eos.append(bool(stopped))
                if req.extra_outputs is not None:
                    req.extra_outputs[group_name] = (g_texts, g_eos)
        finally:
            teardown_report = eval_backend.stop()
            gpu_verified_clear = _teardown_is_verified_clear(teardown_report)
        if not gpu_verified_clear:
            raise RuntimeError(
                f"Streamed GGUF eval llama-server teardown ({req.phase_tag}) did not verify clean "
                f"GPU VRAM/process release ({teardown_report!r}); refusing to resume trainer."
            )
    finally:
        shutil.rmtree(eval_work_dir, ignore_errors=True)
        if pause_state is not None and gpu_verified_clear:
            resume_trainer_after_rollout(
                req.trainer.model,
                getattr(req.trainer, "optimizer", None),
                pause_state,
                ref_model=getattr(req.trainer, "ref_model", None),
                resume_hook=getattr(req.trainer, "_resume_hook", None),
            )
    return completions, completion_ids, eos_flags, pack_completions


def _score_streamed_heldout_reward(
    plan: dict[str, Any],
    rows: list[Mapping[str, Any]],
    heldout_reward: str | Any | None,
    *,
    completions: list[str],
    completion_ids: list[list[int]],
    eos_flags: list[bool],
    plan_samples: int,
) -> Any:
    """Grade llama-server held-out completions into a :class:`HeldoutScore`."""
    from actuator.adapters.trl import measure
    from actuator.eval.heldout import HeldoutScore, pass_at_k

    shown_n = min(int(plan["examples"]), len(rows))
    raw = {
        "metric": "reward",
        "completions": completions,
        "completion_ids": completion_ids,
        "completions_eos": list(eos_flags),
        "finish_reasons": ["stop" if s else "length" for s in eos_flags],
        "truncated": [not s for s in eos_flags],
        "group_ids": [row_idx for row_idx in range(len(rows)) for _ in range(plan_samples)],
        "answers": completions[: shown_n * plan_samples : plan_samples],
        "answers_eos": eos_flags[: shown_n * plan_samples : plan_samples],
        "samples": plan_samples,
    }
    passes: dict[str, float] = {}
    if heldout_reward is None:
        values: tuple[float | None, ...] = tuple(None for _ in rows)
    elif callable(heldout_reward):
        graded = [float(r) if r is not None else None for r in heldout_reward(rows, completions)]
        if plan_samples > 1:
            groups = [
                [v for v in graded[i : i + plan_samples] if v is not None]
                for i in range(0, len(graded), plan_samples)
            ]
            values = tuple(sum(g) / len(g) if g else None for g in groups)
            if all(len(g) == plan_samples for g in groups):
                passes = pass_at_k(groups)
        else:
            values = tuple(graded)
    else:
        expanded_plan = (
            {**plan, "rows": [row for row in rows for _ in range(plan_samples)]}
            if plan_samples > 1
            else plan
        )
        graded_floats = measure.grade(str(heldout_reward), expanded_plan, raw)
        if plan_samples > 1:
            groups_f = [
                graded_floats[i : i + plan_samples]
                for i in range(0, len(graded_floats), plan_samples)
            ]
            values = tuple(sum(g) / len(g) for g in groups_f)
            passes = pass_at_k(groups_f)
        else:
            values = tuple(graded_floats)
    rl_integrity = (
        measure.grade_rl_integrity(str(heldout_reward), plan, raw)
        if isinstance(heldout_reward, str) and heldout_reward.strip()
        else None
    )
    return HeldoutScore(
        metric="reward",
        values=values,
        answers=tuple(raw["answers"]),
        passes=passes,
        answers_eos=tuple(bool(x) for x in raw["answers_eos"]),
        rl_integrity=rl_integrity,
        completions=tuple(completions),
    )


def _eval_streamed_gguf_via_llama_server(
    req: _StreamedEvalRequest,
) -> tuple[Any, dict[str, list[str]]]:
    """Run paired held-out reward and probe-pack evaluations through paused ``llama-server``."""
    from actuator.eval.heldout import HeldoutScore

    plan, rows, plan_samples, bound = _prepare_streamed_eval_plan(req.trainer, req.heldout_plan)
    if req.heldout_plan is not None and not rows and not req.packs and not req.extra_prompt_groups:
        return HeldoutScore(metric="reward", values=(), answers=(), passes={}, answers_eos=()), {}
    heldout_ids, pack_ids, extra_ids = _encode_streamed_eval_prompts(req, plan, rows)
    if (
        not heldout_ids
        and not any(pack_ids.values())
        and not any(ids_list for ids_list, _ in extra_ids.values())
    ):
        empty_ho = (
            HeldoutScore(metric="reward", values=(), answers=(), passes={}, answers_eos=())
            if req.heldout_plan is not None and not rows
            else None
        )
        if req.extra_outputs is not None:
            for group_name in extra_ids:
                req.extra_outputs[group_name] = ([], [])
        return empty_ho, {name: [] for name in req.packs}

    max_prompt_len = max(
        [len(ids) for ids in heldout_ids]
        + [len(ids) for lst in pack_ids.values() for ids in lst]
        + [len(ids) for ids_list, _ in extra_ids.values() for ids in ids_list]
        + [0]
    )
    max_gen_needed = max(
        [bound if heldout_ids else 0, int(req.reading.max_new_tokens) if pack_ids else 0]
        + [g_max for ids_list, g_max in extra_ids.values() if ids_list]
    )
    base_ctx = int(getattr(req.backend, "max_model_len", 2048) or 2048)
    eval_ctx = max(base_ctx, max_prompt_len + max_gen_needed + 64)
    completions, completion_ids, eos_flags, pack_completions = _run_llama_server_eval_session(
        req,
        heldout_prompt_ids=heldout_ids,
        pack_prompt_ids=pack_ids,
        extra_prompt_ids=extra_ids,
        plan_samples=plan_samples,
        bound=bound,
        eval_ctx=eval_ctx,
    )
    heldout_score = (
        _score_streamed_heldout_reward(
            plan,
            rows,
            req.heldout_reward,
            completions=completions,
            completion_ids=completion_ids,
            eos_flags=eos_flags,
            plan_samples=plan_samples,
        )
        if plan is not None
        else None
    )
    return heldout_score, pack_completions


def heldout_bits_per_byte(original: Any, trained: Any) -> dict[str, Any] | None:
    """Compute paired bits per byte on held-out answers (excluding rows truncated on either arm)."""
    if (
        original is None
        or trained is None
        or getattr(original, "metric", None) not in ("nll", "bits_per_byte")
        or getattr(trained, "metric", None) not in ("nll", "bits_per_byte")
    ):
        return None
    from actuator.audit.receipt import compute_bits_per_byte
    from actuator.eval.heldout import uses_bpb_comparison

    sides = (original, trained)
    bpb_primary = uses_bpb_comparison(original, trained)
    has_raw_fields = all(
        len(getattr(side, "raw_answer_utf8_bytes", ())) == side.n
        and len(getattr(side, "total_nll_nats", ())) == side.n
        for side in sides
    )
    if has_raw_fields:
        nats = [0.0, 0.0]
        spelt = [0, 0]
        truncated_excluded = 0
        for index in range(original.n):
            trunc_o = index < len(original.was_truncated) and bool(original.was_truncated[index])
            trunc_t = index < len(trained.was_truncated) and bool(trained.was_truncated[index])
            if trunc_o or trunc_t:
                truncated_excluded += 1
                continue
            rows = [
                (side.total_nll_nats[index], side.raw_answer_utf8_bytes[index]) for side in sides
            ]
            if any(
                nll is None or not math.isfinite(float(nll)) or count is None or int(count) <= 0
                for nll, count in rows
            ):
                continue
            for at, (nll, count) in enumerate(rows):
                nats[at] += float(nll)
                spelt[at] += int(count)
        if not spelt[0] or not spelt[1]:
            return None
        before = compute_bits_per_byte(nats[0], spelt[0])
        after = compute_bits_per_byte(nats[1], spelt[1])
        if before is None or after is None:
            return None
        result: dict[str, Any] = {
            "original": before,
            "trained": after,
            "delta": after - before,
            "utf8_bytes": spelt[1],
            "truncated_rows_excluded_from_bpb": truncated_excluded,
        }
        if bpb_primary:
            result["primary_metric"] = "bits_per_byte"
        return result

    if any(len(side.answer_tokens) != side.n or len(side.answer_bytes) != side.n for side in sides):
        return None
    nats = [0.0, 0.0]
    spelt = [0, 0]
    for index in range(original.n):
        rows = [
            (side.values[index], side.answer_tokens[index], side.answer_bytes[index])
            for side in sides
        ]
        if any(
            value is None or not math.isfinite(value) or not tokens or not count
            for value, tokens, count in rows
        ):
            continue
        for at, (value, tokens, count) in enumerate(rows):
            nats[at] += float(value) * int(tokens)
            spelt[at] += int(count)
    if not spelt[0] or not spelt[1]:
        return None
    before = compute_bits_per_byte(nats[0], spelt[0])
    after = compute_bits_per_byte(nats[1], spelt[1])
    if before is None or after is None:
        return None
    return {"original": before, "trained": after, "delta": after - before, "utf8_bytes": spelt[1]}


def _run_trajectory_integrity_audit(
    heldout_plan: Mapping[str, Any] | None,
    trained_heldout: Any,
    run_dir: Path,
) -> dict[str, Any] | None:
    """Audit trained model completions for checker shortcuts."""
    from actuator.cli.launch import COMPLETIONS_FILE
    from actuator.probes.integrity import audit_eval_trajectories

    episodes: list[dict[str, Any]] = []
    source = "held-out answers"
    if trained_heldout is not None:
        values = list(getattr(trained_heldout, "values", None) or ())
        written = list(getattr(trained_heldout, "completions", None) or ())
        if values and written and len(written) % len(values) == 0:
            per_row = len(written) // len(values)
            answers = [(str(text or ""), values[i // per_row]) for i, text in enumerate(written)]
        else:
            shown = list(getattr(trained_heldout, "answers", None) or ())
            answers = [
                (str(text or ""), values[i] if i < len(values) else None)
                for i, text in enumerate(shown)
            ]
        for answer, raw in answers:
            reward = float(raw) if isinstance(raw, (int, float)) and math.isfinite(raw) else None
            episodes.append({"completion": answer, "reward": reward})
    completions_path = run_dir / COMPLETIONS_FILE
    if not episodes and completions_path.is_file():
        source = "training answers"
        with contextlib.suppress(OSError), completions_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, Mapping):
                    episodes.append(dict(row))
    if not episodes:
        return None
    return audit_eval_trajectories(episodes, source=source)
