"""The choices a step can make: how a sentence names each, where it is set, how to take it back."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import re
from collections.abc import Callable, Mapping
from operator import attrgetter
from typing import Any, NamedTuple

from actuator.recipes.compat.files import first_row, has_pictures, on_disk
from actuator.recipes.compat.step import Step, by_judge, reward_names
from actuator.recipes.contracts import (
    GGUF_K_QUANT_RE,
    GGUF_UNQUANTIZED_KV,
    PACKED,
    STE_QAT_SCHEMES,
)
from actuator.recipes.schema import HARBOR, OPENENV, VERIFIERS


def _plays_elsewhere(transform: Any) -> bool:
    """Whether its tasks are played by something that does not say how many there are."""
    named = str(transform.environment or "")
    return bool(transform.external_agent or named and not named.startswith("env:"))


class Choice(NamedTuple):
    """One choice a step can make: its name in a sentence, and the setting that makes it.

    ``setting`` is a path in the recipe or an option of the block, with the values that make the
    choice where being set is not enough (``training.engine: mlx``, ``transform.kind: not sft``).
    ``when`` is a fact of the step, or a question to it, where no value shows the choice. ``off`` is
    the value that takes the choice back; nothing means to leave the setting out. ``undo`` says how
    where no single setting does it.
    """

    said: str
    setting: str = ""
    when: str | Callable[[Step], Any] = ""
    off: Any = None
    undo: str = ""

    @property
    def key(self) -> str:
        return self.setting.partition(":")[0]

    def made(self, step: Step) -> bool:
        if self.when:
            return bool(self.when(step) if callable(self.when) else attrgetter(self.when)(step))
        values = self.setting.partition(": ")[2]
        value = step.value(self.key)
        named = str(value).lower() in values.removeprefix("not ").split("|")
        return named != values.startswith("not ") if values else bool(value)

    def name(self, step: Step) -> str:
        value = step.value(self.key) if self.key else None
        shown = f": {value}" if isinstance(value, (str, int, float)) else ""
        return f"{self.said} (`{self.key}{shown.lower()}`)" if value else self.said

    @property
    def way_out(self) -> str:
        if self.undo or self.off is None:
            return self.undo or (self.key and f"remove `{self.key}`")
        return f"set `{self.key}: {str(self.off).lower()}`"

    @property
    def button(self) -> dict[str, Any] | None:
        """The change that Studio offers, under the name its form has for the setting."""
        if not self.key or self.undo:
            return None
        if self.key in ("lora", "lora.r"):
            return {"set": {"full_finetuning": self.key == "lora"}}
        section, _, name = self.key.rpartition(".")
        name = _FORM_KEYS.get(self.key, self.key if section == "trainer_args" else name)
        return {"set": {name: self.off}}


_FORM_KEYS = {
    "quantization": "quant",
    "lora.targets": "lora_targets",
    "transform.kind": "goal",
    "transform.teacher_model": "teacher",
    "export.format": "export",
    "eval.mode": "eval",
    "eval.checks": "eval",
    "control.preserve.project_conflicts": "agem",
    "control.preserve": "preserve_kl",
    "control.preserve.kl_coef": "preserve_kl",
}


def _mixes_rows(run: Step) -> bool:
    """Whether a layer of the model would read across the lines between unpadded examples.

    Transformers' attention keeps windows apart; Actuator's own knows full attention only.
    """
    ours = run.engine == "actuator"
    windows = {*(run.model.layer_types or ("",))} <= {"full_attention", "sliding_attention"}
    return (ours and run.model.is_mla) or (run.model.is_hybrid and (ours or not windows))


def _reentrant(run: Step) -> bool:
    """Whether a checkpointing option asks for the way that runs each layer twice."""
    for key in ("gradient_checkpointing_kwargs", "activation_checkpointing_kwargs"):
        said = run.args.get(key) or {}
        said = json.loads(said) if isinstance(said, str) and said.startswith("{") else said
        if isinstance(said, Mapping) and said.get("use_reentrant"):
            return True
    return False


def _biased_sampling(run: Step) -> bool:
    """Whether answers are drawn with more than a temperature."""
    neutral = {"min_p": 0, "repetition_penalty": 1, "top_k": 0, "top_p": 1}
    return any(run.args.get(key) not in (None, value) for key, value in neutral.items())


def takes_turns(run: Step) -> bool:
    """Whether an agent run trains on the GPU of its vLLM server while that sleeps."""
    if run.method != "grpo" or not run.harnesses or run.agent_on_mac:
        return False
    alone = run.cards == 1 and run.gpus <= 1 and not run.has_server
    mode = run.t.execution_mode
    return mode == "sleep_wake_1gpu" or (mode != "shared_vllm_async" and alone)


def _reads_original(run: Step) -> bool:
    """Whether the original model is asked again and again while the run changes a copy of it."""
    own = run.t.teacher_model_kind == "base" and run.method in ("self_distill", "sdpo")
    kept = run.kept and (run.kept.kl_coef > 0 or run.kept.safety_anchor)
    held = run.method == "grpo" and run.recipe.effective_grpo_beta() > 0
    return bool(own or kept or held or run.method in ("dpo", "kto", "circuit_breaker"))


def _lone_adapter(run: Step) -> bool:
    """Whether a vLLM that holds the original weights gets the adapter and nothing else."""
    apart = run.harnesses or run.s.vllm_mode == "sequential" or run.s.vllm_sync == "adapter"
    student = run.block.cuda_gpus > 1 and run.s.vllm_sync != "merged"
    return bool(run.recipe.lora and (apart or student))


def _kept_beside_vllm(run: Step) -> bool:
    beside = run.method == "grpo" and (run.s.vllm_mode == "async" or run.harnesses)
    return bool(beside and (run.recipe.effective_grpo_beta() > 0 or run.control.adaptive_kl))


def _answers_beside(run: Step) -> bool:
    asked = run.s.vllm_mode == "async" or run.t.execution_mode == "shared_vllm_async"
    return asked and run.block.cuda_gpus < 2


def _second_copy(run: Step) -> bool:
    """Whether TRL keeps the original whole, because there is no adapter to switch off."""
    if run.recipe.lora or run.method not in ("grpo", "dpo"):
        return False
    scored = run.args.get("precompute_ref_log_probs") is True
    return run.recipe.effective_grpo_beta() > 0 if run.method == "grpo" else not scored


def _eager_kl(run: Step) -> bool:
    """Whether the kernel that saves memory cannot compute how far a run is from the original."""
    saved = run.recipe.lora_args.get("modules_to_save") or ()
    plain = run.recipe.lora and "lm_head" not in saved and run.s.dtype != "float16"
    return run.on in ("cpu", "mps") or not plain


def _answers_nothing(run: Step) -> bool:
    taught = run.method == "distill" and run.s.distill_on_policy
    return not taught and run.method not in ("grpo", "sdpo")


def _in_32_bits(run: Step) -> bool:
    stated = run.s.dtype or run.recipe.lora or run.optimizer or run.recipe.quantization
    return run.s.dtype == "float32" or not stated


def _average_teacher(run: Step) -> bool:
    own = run.method in ("self_distill", "sdpo")
    return own and (run.t.teacher_model_kind or "ema") == "ema"


def _lifts_no_4bit(run: Step) -> bool:
    """Whether vLLM runs in a process of its own that gets the trained weights in 16 bits.

    One that reads the adapter from disk holds the 4-bit model itself.
    """
    if run.s.vllm_mode == "sequential":
        return run.vllm_elsewhere and bool(run.model.quantization_config)
    return run.vllm_elsewhere and not run.harnesses


def _reads_no_4bit(run: Step) -> bool:
    """Whether the vLLM installed here needs a package more for 4-bit weights."""
    if not run.s.use_vllm or run.vllm_elsewhere or importlib.util.find_spec("vllm_bnb_plugin"):
        return False
    try:
        release = importlib.metadata.version("vllm").split(".")[:2]
    except importlib.metadata.PackageNotFoundError:
        return False
    return [int(part) for part in release if part.isdigit()] >= [0, 28]


def _scales_output(run: Step) -> bool:
    """Whether the model may change its scores after the output layer."""
    compares = run.method in ("dpo", "orpo", "simpo", "grpo")
    return compares and run.model.model_type not in _PLAIN_OUTPUT


def _loses_images(step: Step) -> bool:
    o = step.options
    text_only = step.kind == "quantize_gguf" and (o.text_only or o.trim_vocab)
    return step.kind.startswith("quantize_") and not (text_only or o.multimodal_export)


def _few_bits(step: Step) -> bool:
    if step.kind != "quantize_gguf":
        return step.kind == "quantize_mlx" and (step.options.q_bits or 4) < 3
    return any(re.match("iq1|iq2|tq1|tq2|q1_|q2_", name) for name in step.quants)


def _unguided(step: Step) -> bool:
    """Whether nothing told a quantization, or the training before it, what may be lost."""
    o = step.options
    guided = (
        o.imatrix
        or o.imatrix_path
        or o.get("calibration_mode")
        or step.budgeted
        or step.after("imatrix", "recovery_qat", "qat")
        or step.kind != "quantize_gguf"
    )
    return not guided and not any(s.trains and s.s.qat_scheme for s in step.before)


def _live_runs(run: Step) -> bool:
    """Whether the data are tasks that an agent program is still to play."""
    recorded = run.after("capture") or any(role == "traces" for role, _ in run.taken)
    plays = run.options.harness or run.options.harnesses
    plays = plays and run.kind != "trace_sft"  # there it says who made the traces
    return not recorded and bool(plays or str(run.t.dataset or "").startswith("harbor:"))


def _rarely_right(run: Step) -> bool:
    learned = run.after("sft", "trace_sft", "trace_repair", "distill", "sdft")
    if learned or run.options.warm_start or run.t.init_adapter_path:
        return False
    stated = (step.options.base_pass_rate for step in (run, *reversed(run.before)))
    rate = next((float(rate) for rate in stated if rate is not None), None)
    return rate is not None and rate < 0.1


def _not_bpe(run: Step) -> bool:
    from actuator.compress.vocab_adapt import inspect_tokenizer_model_type

    named = run.recipe.tokenizer or run.model_name
    return inspect_tokenizer_model_type(named, allow_hub=False) not in (None, "BPE")


def _compares_audits(run: Step) -> bool:
    asked = {"safety", "science"} & {*run.recipe.canary_suites}
    return bool(asked or run.recipe.eval.safety_audit or run.recipe.eval.epistemic)


# Model types whose output layer Liger's chunked log-probabilities reproduce exactly.
_PLAIN_OUTPUT = ("llama", "mistral", "qwen2", "qwen3", "qwen3_5_text")
_BESIDE_LORA = ("modules_to_save", "trainable_token_indices", "use_dora")
_LOADING = {"trust_remote_code", "attn_implementation", "dtype", "torch_dtype"}
_NO_DEVICE = "remove `training.device` and `training.dtype`"
_MODEL = {
    "hybrid": Choice("a model whose layers are not all full attention", when="model.is_hybrid"),
    "experts": Choice("a mixture of experts", when="is_moe"),
    "hashed_words": Choice(
        "a model that looks words up by hashes of their numbers", when="model.has_ple"
    ),
    "one_kv": Choice("a model that keeps keys and values together", when="model.is_mla"),
    "dense": Choice("a dense model", when=lambda s: s.is_moe is False),
    "not_nvidia": Choice(
        "a computer without an NVIDIA GPU",
        when=lambda s: s.on not in ("", "cuda") and s.engine != "mlx",
        undo="run it on a computer that has one",
    ),
    "not_a_mac": Choice(
        "a computer that is not a Mac",
        when=lambda s: s.asked.machine and s.asked.machine.kind != "mps",
        undo="run it on a Mac",
    ),
    "no_torchao": Choice("a computer that TorchAO is not built for", when="builds_no_torchao"),
}
_TRAINING = {
    # The model, and how its weights are held
    "gguf": Choice("a packed GGUF model", when="is_gguf", undo="train the 16-bit model"),
    "pictures": Choice("a model or examples with pictures", when="reads_pictures"),
    "more_than_text": Choice(
        "a model that takes more than text",
        when=lambda r: (
            r.reads_pictures or "ConditionalGeneration" in " ".join(r.model.architectures)
        ),
    ),
    "converted": Choice(
        "a model made by `convert`", when=lambda r: r.model.model_type == "qwen3_5_text"
    ),
    "full_weights": Choice("training all weights", "lora.r", lambda r: r.recipe.lora is None, 16),
    "lora": Choice("a LoRA adapter", "lora"),
    "changing_start": Choice(
        "an adapter start that moves a part of the original weights into the adapter",
        "lora_args.init_lora_weights",
        "recipe.rewrites_base",
    ),
    "trained_bias": Choice(
        "a trained bias in the original's layers",
        "lora_args.bias",
        lambda r: any(one.get("bias") in ("all", "lora_only") for one in r.adapters),
    ),
    "bias": Choice(
        "a bias in the adapter",
        "lora_args.lora_bias",
        lambda r: any(one.get("lora_bias") for one in r.adapters),
    ),
    "beside_lora": Choice(
        "parts trained beside the LoRA matrices",
        when=lambda r: any(one.get(key) for one in r.adapters for key in _BESIDE_LORA),
        undo=f"remove `{'`, `'.join(_BESIDE_LORA)}` from `lora_args`",
    ),
    "load_options": Choice(
        "loading options that vLLM does not get",
        "model_args",
        lambda r: {*r.recipe.model_args} - _LOADING,
    ),
    "earlier_adapter": Choice("an earlier adapter", "transform.init_adapter_path"),
    "stored_packed": Choice(
        "a model that is stored quantized",
        when=lambda r: r.model.quantization_config and not r.is_gguf,
        undo="name its 16-bit original",
    ),
    "four_bit": Choice("4-bit weights", "quantization"),
    "nf4": Choice("4 bits for NVIDIA GPUs", "quantization: nf4", off="affine4"),
    "packed_experts": Choice("4-bit experts", "training.experts_in_4bit"),
    "qat": Choice("quantization-aware training", "training.qat_scheme"),
    "unsloth_qat": Choice(
        "a scheme that only Unsloth trains",
        "training.qat_scheme: int8-int4|phone-deployment|cactus",
    ),
    "our_qat": Choice(
        "a scheme that Unsloth does not train",
        "training.qat_scheme: mxfp4|ste-1.58|ste-2bit|fp8-int4",
    ),
    "qat_full": Choice(
        "quantization-aware training",
        "training.qat_scheme",
        lambda r: r.s.qat_scheme and r.engine != "unsloth",
    ),
    "torchao_qat": Choice(
        "quantization-aware training by TorchAO",
        "training.qat_scheme",
        lambda r: r.s.qat_scheme and r.engine != "mlx" and r.s.qat_scheme not in STE_QAT_SCHEMES,
    ),
    "fp8": Choice("FP8 training", "training.fp8_training"),
    "other_dtype": Choice(
        "weights in another format than bfloat16", "training.dtype: float32|float16", off="bfloat16"
    ),
    "float32": Choice("weights in 32 bits", "training.dtype", _in_32_bits, "bfloat16"),
    "template": Choice("a chat template of its own", "training.chat_template"),
    "tables_offloaded": Choice(
        "word tables kept in memory", "training.engram_offload: gpu|ram|ssd"
    ),
    "words_offloaded": Choice("word vectors kept off the GPU", "training.ple_cpu_offload"),
    "new_words": Choice("words added to the vocabulary", "vocab_adapt"),
    "new_words_beside": Choice(
        "new words trained beside an adapter",
        "vocab_adapt.embedding_training: modules_to_save",
        off="full",
    ),
    "new_words_full": Choice("all word vectors trained", "vocab_adapt.embedding_training: full"),
    "shared_part": Choice(
        "LoRA on the shared part of the experts", "lora.targets: shared-backbone"
    ),
    "trained_router": Choice("a trained expert router", "training.moe_router: train"),
    # The engine, and where things run
    "mlx": Choice("the Mac engine", "training.engine: mlx"),
    "unsloth": Choice("the Unsloth engine", "training.engine: unsloth"),
    "not_unsloth": Choice(
        "another engine than Unsloth", "training.engine: not unsloth", off="unsloth"
    ),
    "one_card": Choice(
        "a computer with one NVIDIA GPU", when=lambda r: r.cards == 1 and not r.has_server
    ),
    "nvidia_device": Choice("training on an NVIDIA GPU", "training.device: cuda", undo=_NO_DEVICE),
    "on_cpu": Choice("training on the processor", "training.device: cpu", undo=_NO_DEVICE),
    "many_gpus": Choice(
        "several GPUs", when=lambda r: r.gpus > 1 or r.sharded, undo="train with `--gpus 1`"
    ),
    "sharded": Choice(
        "a model spread over GPUs",
        "trainer_args.fsdp",
        "sharded",
        undo="let each GPU hold the model whole (a smaller model, batch or length, and no "
        "`--fsdp-offload`)",
    ),
    "fsdp_offload": Choice(
        "a model spread over GPUs and kept in main memory",
        when="asked.offload",
        undo="leave out `--fsdp-offload`",
    ),
    "trains_on_one": Choice(
        "training on one GPU",
        when=lambda r: r.gpus <= 1,
        undo="add `--gpus 2` or more (on one GPU, `--low-memory` lowers memory)",
    ),
    "deepspeed": Choice("DeepSpeed", "trainer_args.deepspeed"),
    "offload": Choice("layers streamed from memory", "training.offload_layers", "offloads"),
    "streamed_gguf": Choice(
        "a packed GGUF model streamed from memory",
        "training.offload_layers",
        lambda r: r.is_gguf and r.method == "grpo" and r.offloads and not r.s.use_vllm,
    ),
    "cpu_activations": Choice("activations kept in memory", "training.cpu_offload_activations"),
    "moved_activations": Choice("activations moved by PyTorch", "training.activation_offloading"),
    "segments": Choice("expandable memory segments", "training.expandable_segments"),
    "no_checkpointing": Choice(
        "no gradient checkpointing", "training.gradient_checkpointing: false"
    ),
    "reentrant": Choice(
        "reentrant checkpointing", "trainer_args.gradient_checkpointing_kwargs", _reentrant
    ),
    "packing": Choice("packed examples", "training.packing"),
    "other_attention": Choice("a model with other layers than full attention", when=_mixes_rows),
    "padding_free": Choice("batches without padding", "training.padding_free"),
    "sparse_attention": Choice("sparse attention", "training.sparse_attention"),
    "liger": Choice("Liger's kernels", "training.use_liger_kernel"),
    "liger_layers": Choice(
        "Liger's kernels in every layer",
        "training.use_liger_kernel",
        lambda r: r.s.use_liger_kernel and r.method != "dpo",
    ),
    "chunked_loss": Choice(
        "a loss in chunks", "trainer_args.loss_type: chunked_nll", undo="use `nll` or `dft`"
    ),
    "scaled_output": Choice("a model that may scale its scores", when=_scales_output),
    "small_optimizer": Choice(
        "an 8-bit or paged optimizer",
        "training.optim",
        lambda r: re.match("paged_|.*(bnb|8bit)", r.s.optim or ""),
        "adamw_torch",
    ),
    "own_optimizer": Choice("Actuator's own optimizer", "training.optim", "optimizer"),
    "other_method": Choice(
        "a method it was not made for",
        "transform.kind",
        lambda r: r.optimizer and r.method not in r.optimizer.supported_kinds,
        "sft",
    ),
    # Who writes the answers, and how they are scored
    "vllm": Choice("answers from vLLM", "training.use_vllm"),
    "no_vllm": Choice("answers without vLLM", "training.use_vllm: false|none", off=True),
    "vllm_here": Choice(
        "vLLM on the training GPU",
        "training.use_vllm",
        lambda r: r.s.use_vllm and not r.vllm_elsewhere,
    ),
    "vllm_elsewhere": Choice(
        "vLLM beside or between training",
        "training.vllm_mode",
        lambda r: r.vllm_elsewhere and r.s.vllm_weight_sharing != "auto",
    ),
    "vllm_apart": Choice("vLLM in a process of its own", "training.vllm_mode", "vllm_elsewhere"),
    "held_4bit": Choice("a model held in 4 bits", "quantization", "held_in_4bit"),
    "served_16bit": Choice("a vLLM that gets 16-bit weights", "training.use_vllm", _lifts_no_4bit),
    "vllm_16bit": Choice("the vLLM installed here", "training.use_vllm", _reads_no_4bit),
    "vllm_in_turn": Choice("vLLM and training taking turns", "training.vllm_mode: sequential"),
    "vllm_beside": Choice("vLLM beside training", "training.vllm_mode", _answers_beside),
    "not_beside": Choice(
        "answers that no vLLM beside training writes",
        when=lambda r: not (r.s.use_vllm and r.s.vllm_mode == "async"),
        undo="set `training.use_vllm: true` and `training.vllm_mode: async`",
    ),
    "sharing": Choice(
        "weights shared with vLLM", "training.vllm_weight_sharing: auto|shared|sleep"
    ),
    "one_copy": Choice(
        "one copy of the weights for vLLM and training",
        "training.vllm_weight_sharing: shared",
        off="sleep",
    ),
    "sleeping_vllm": Choice("a vLLM that sleeps", "trainer_args.vllm_enable_sleep_mode"),
    "answers_nothing": Choice(
        "a method that writes no answers", "transform.kind", _answers_nothing, "grpo"
    ),
    "adapter_sync": Choice("an adapter sent on its own", "training.vllm_sync: adapter"),
    "lone_adapter": Choice("a vLLM that gets nothing but the adapter", when=_lone_adapter),
    "merge_aware": Choice("training for the merged model", "training.lora_merge_aware"),
    "kv_cache": Choice("the compressed answer cache", "training.rollout_kv_cache", "compresses_kv"),
    "agent": Choice("an agent program", "transform.harness", "harnesses"),
    "agent_training": Choice(
        "training with an agent program in containers",
        when="trains_agent",
        undo="improve only its instructions with `harness_refine`",
    ),
    "live_runs": Choice(
        "live runs of an agent program",
        when=_live_runs,
        undo="record runs first (`actuator proxy start`), and train on those",
    ),
    "finished_examples": Choice(
        "a method that learns from finished examples",
        "transform.kind: sft|dpo|kto|orpo|simpo",
        undo="train with `harness_adapter`",
    ),
    "rarely_right": Choice(
        "a model that solves almost none of these tasks",
        when=_rarely_right,
        undo="train on worked examples first (`trace_sft` or `sft`)",
    ),
    "fresh_start": Choice(
        "learning from its own tries",
        "kind: grpo|harness_adapter",
        undo="set `warm_start: true` if the model has seen some",
    ),
    "outside_agent": Choice("an outside agent", "transform.external_agent"),
    "agent_in_turn": Choice(
        "an agent run that shares one GPU with vLLM",
        when=takes_turns,
        undo="name a vLLM server on another GPU in `trainer_args.vllm_server_base_url`",
    ),
    "async_kl": Choice(
        "staying close to the original in a run beside vLLM",
        "training.beta",
        _kept_beside_vllm,
        0.0,
    ),
    "resumed": Choice("a run that goes on from a checkpoint", "training.resume_from_checkpoint"),
    "episodes": Choice(
        "a multi-turn environment, tools or an agent program",
        when="plays_episodes",
        undo="score single answers with `transform.reward`",
    ),
    "verifiers": Choice(
        "a Verifiers environment",
        "transform.environment",
        lambda r: str(r.t.environment or "").startswith(VERIFIERS),
    ),
    "each_reward": Choice(
        "each reward on its own scale", "transform.reward_normalization: per_reward"
    ),
    "whole_step": Choice(
        "rewards scaled over a whole step", "transform.reward_normalization: batch"
    ),
    "unscaled": Choice("a loss without scaling", "training.loss_type", "unscaled"),
    "combined_rewards": Choice("combined rewards", "transform.reward_combinator"),
    "veto": Choice("a judge that only takes points away", "transform.rubric_mode: veto"),
    "group_judge": Choice(
        "a judge that ranks the answers of a group",
        "transform.reward",
        lambda r: "judge:group:" in (r.t.reward or "").lower(),
        "judge:MODEL",
    ),
    "by_rule": Choice(
        "a reward that scores by rule",
        "transform.reward",
        lambda r: not all(map(by_judge, reward_names(r.t.reward))),
        undo="leave the judge out",
    ),
    "shaped": Choice(
        "points for short answers",
        "transform.efficiency_weight",
        lambda r: r.t.efficiency_weight,
    ),
    "episode_norm": Choice(
        "answers weighted by their length",
        "transform.token_weight_mode: episode_token_norm",
        off="uniform",
    ),
    "guided": Choice(
        "a teacher beside the reward",
        "transform.teacher_model",
        lambda r: r.method == "grpo" and r.t.teacher_model,
    ),
    "adaptive_entropy": Choice("adaptive entropy", "trainer_args.use_adaptive_entropy"),
    "wide_head": Choice("a 32-bit output layer", "trainer_args.cast_lm_head_to_fp32"),
    "sampling": Choice(
        "top_k, top_p, min_p or a repetition penalty",
        when=_biased_sampling,
        undo="remove them from `trainer_args`",
    ),
    "filter": Choice("examples chosen by pass rate", "pre_flight.filter_pass_rate"),
    # What the run compares, protects and writes
    "best": Choice(
        "picking the best checkpoint",
        "training.select_best",
        lambda r: r.s.select_best or r.args.get("load_best_model_at_end"),
    ),
    "midway_scores": Choice("scores during training", "probe_scores"),
    "graft": Choice("gradient routing (GRAFT)", "training.route_flagged"),
    "steered": Choice("the training controls", "control", "control.is_active"),
    "agem": Choice(
        "A-GEM",
        "control.preserve.project_conflicts",
        lambda r: r.kept and r.kept.project_conflicts,
    ),
    "nothing_kept": Choice(
        "nothing that holds the run close to the original",
        "control.preserve.kl_coef",
        lambda r: not r.anchored,
        0.05,
    ),
    "kept_close": Choice(
        "staying close to the original by switching the adapter off",
        "control.preserve",
        lambda r: r.anchored and (r.method != "grpo" or (r.kept and r.kept.safety_anchor)),
    ),
    "reads_original": Choice(
        "a loss that asks the original model by switching the adapter off", when=_reads_original
    ),
    "audits": Choice(
        "the safety or honesty comparison",
        when=_compares_audits,
        undo="run `eval_safety` or `eval_epistemic` on the finished model",
    ),
    "skills_check": Choice(
        "the general-skills check", "eval.canary", "recipe.canary_suites", False
    ),
    "packs": Choice("a check with a pack of prompts", "eval.checks", "packs"),
    "strict_check": Choice(
        "the strict check", "eval.mode", lambda r: r.recipe.eval.mode == "strict"
    ),
    "library_settings": Choice(
        "settings of TRL, PEFT or transformers",
        when=lambda r: r.args or r.recipe.lora_args or r.recipe.model_args,
        undo="remove `trainer_args`, `lora_args` and `model_args`",
    ),
    "merged": Choice(
        "a merged 16-bit export",
        "export.format",
        lambda r: r.recipe.saved_as == "merged",
        "adapter",
    ),
    "adapter_only": Choice(
        "an export of the adapter alone",
        "export.format",
        lambda r: r.recipe.saved_as != "merged",
        "merged",
    ),
    "gguf_adapter": Choice(
        "an adapter as a GGUF file",
        "export.format",
        lambda r: "lora-gguf" in r.recipe.formats,
        "adapter",
    ),
    "bundled": Choice(
        "a bundle", "export.format", lambda r: "bundle" in r.recipe.formats, "adapter"
    ),
    "merge_back": Choice("blending the result back", "transform.merge_back"),
    # Methods
    "grpo": Choice("reinforcement learning", "transform.kind: grpo", off="sft"),
    "not_sft": Choice("a method other than `sft`", "transform.kind: not sft", off="sft"),
    "reroutes": Choice("a circuit breaker", "transform.kind: circuit_breaker", off="sft"),
    "teaches_vectors": Choice(
        "a teacher for a model that makes vectors",
        "transform.teacher_model",
        lambda r: r.method == "embed" and r.t.teacher_model,
    ),
    "not_gist": Choice("a loss that asks no teacher", "transform.embed.loss: not gist", off="gist"),
    "not_sft_or_distill": Choice(
        "a method other than `sft` or `distill`", "transform.kind: not sft|distill", off="sft"
    ),
    "not_sft_or_grpo": Choice(
        "a method other than `sft` or `grpo`", "transform.kind: not sft|grpo", off="sft"
    ),
    "on_policy": Choice("a student that learns from its own answers", "training.distill_on_policy"),
    "given_answers": Choice(
        "a student that learns from given answers",
        "training.distill_on_policy",
        lambda r: r.method == "distill" and not r.s.distill_on_policy,
        True,
    ),
    "many_teachers": Choice(
        "several teachers",
        "transform.teacher_models",
        lambda r: r.method == "distill" and len(r.t.teacher_models or ()) > 1,
    ),
    "two_servers": Choice(
        "a method with a server for the student and one for the teacher",
        "transform.kind",
        lambda r: r.block.cuda_gpus > 1,
        "distill",
    ),
    "teachers_unnamed": Choice(
        "a student's server without `transform.teacher_server_urls`",
        "trainer_args.vllm_server_base_url",
        lambda r: r.has_server and not r.has_teacher_servers,
    ),
    "asynchronous_teachers": Choice(
        "distillation from teachers on servers", "transform.kind: mopd", off="distill"
    ),
    "specialists": Choice(
        "a start merged from specialist adapters", "transform.uni_mopd_init_adapters"
    ),
    "average_teacher": Choice(
        "an average of the model as teacher",
        "transform.teacher_model_kind",
        _average_teacher,
        "base",
    ),
    "tilt": Choice("skill cards that tilt the teacher's words", "transform.skald_tilt_init"),
    "single_tokens": Choice(
        "a comparison of single tokens",
        "trainer_args.distillation_mode",
        lambda r: r.distillation_mode == "sampled_token",
        "full_logits",
    ),
    "own_loop": Choice(
        "a method that trains no text model", "transform.kind", "block.own_loop", "sft"
    ),
    "one_gpu": Choice("a method that trains on one GPU", "transform.kind", "block.one_gpu", "sft"),
    "other_engine": Choice(
        "a method that engine does not train",
        "transform.kind",
        lambda r: r.engine in ("mlx", "unsloth") and r.engine not in r.block.engines,
        "sft",
    ),
    "copied_runs": Choice("copying whole runs of an agent", "kind: trace_sft", undo="copy first"),
    "better_harness": Choice(
        "an agent program that was improved since",
        when=lambda r: r.after("harness_refine", "coopt"),
    ),
    "found_words": Choice("new words found in your examples", "vocab_adapt.expand_k"),
    "not_bpe": Choice(
        "a tokenizer that does not join parts of words",
        when=_not_bpe,
        undo="name the words yourself in `vocab_adapt.add_tokens`",
    ),
    # Settings that one engine, one method or one server mode has a use for
    "counted_passes": Choice("a length in passes", "budget.epochs", undo="give `budget.steps`"),
    "uncounted": Choice(
        "a run without rows of its own",
        when=lambda r: not r.t.dataset and (_plays_elsewhere(r.t) or r.method == "circuit_breaker"),
        undo="name rows in `transform.dataset`",
    ),
    "own_length": Choice("a length of your own", when=lambda r: r.stated("training.max_length")),
    "unpadded_elsewhere": Choice(
        "batches without padding outside Actuator's engine",
        "training.padding_free",
        lambda r: r.s.padding_free and not r.s.packing and r.engine != "actuator",
    ),
    "asynchronous": Choice("vLLM in `async` mode", "training.vllm_mode: async"),
    "uncorrected": Choice(
        "a loss that is not corrected for older answers",
        "trainer_args.vllm_importance_sampling_correction: false",
        off=True,
    ),
    "answers_weight": Choice(
        "a weight between teacher and given answers", "training.distill_weight"
    ),
    "not_grpo": Choice("a method other than `grpo`", "transform.kind: not grpo", off="grpo"),
    "not_grpo_or_mopd": Choice(
        "a method other than `grpo` or `mopd`", "transform.kind: not grpo|mopd", off="grpo"
    ),
    "vectors": Choice("a model that makes vectors or scores pairs", "transform.kind: embed|rerank"),
    "scores_answers": Choice("a reward model", "transform.kind: reward"),
    "writes_text": Choice(
        "a method that trains a text model", "transform.kind", lambda r: not r.block.frozen_model
    ),
    "qat_warmup": Choice("a slow start of that training", "training.qat_warmup_steps", off=0),
    "limited_memory": Choice("a limit on GPU memory", "training.vram_limit_gb"),
    "dropout": Choice("dropout", "lora.dropout", off=0),
    "named_layers": Choice(
        "layers named one by one",
        "lora.targets",
        lambda r: r.recipe.lora and isinstance(r.recipe.lora.targets, tuple),
        "all-linear",
    ),
    "asked_packed": Choice("training on packed weights", "training.gguf_packed: true", off="auto"),
    "asked_unpacked": Choice(
        "training on unpacked weights", "training.gguf_packed: false", off="auto"
    ),
    "not_gguf": Choice("a model that is no GGUF file", when=lambda r: not r.is_gguf),
    "loop_breaker": Choice("training against endless loops", "transform.antidoom_enabled"),
    "abstention": Choice("a reward for `I do not know`", "transform.graceful_abstention"),
    "examples": Choice("examples", "transform.dataset"),
    "shown_pictures": Choice(
        "examples with pictures",
        "transform.dataset",
        lambda r: has_pictures(r.t.dataset),
        undo="give examples without them",
    ),
    "unread_rows": Choice(
        "rows that may hold pictures",
        "transform.dataset",
        lambda r: r.model.has_processor and not on_disk(r.t.dataset),
    ),
    "answered": Choice(
        "a student that is given the answers",
        "transform.dataset",
        lambda r: r.method == "distill" and {"messages", "completion"} & {*first_row(r.t.dataset)},
        undo="give prompts without answers",
    ),
    "judged_by_itself": Choice(
        "a check that scores with that reward",
        "eval.checks",
        lambda r: {*r.recipe.probes} & {one.split("=")[0] for one in reward_names(r.t.reward)},
        undo="name another check in `eval.checks`",
    ),
    "reward": Choice("a reward", "transform.reward"),
    "environment": Choice("an environment", "transform.environment"),
    "tools": Choice("tools", "transform.tools"),
    "container_tasks": Choice(
        "tasks in containers",
        "transform.environment",
        lambda r: str(r.t.environment or "").startswith(HARBOR),
    ),
    "played_in_step": Choice(
        "container tasks without an agent program",
        "transform.environment",
        lambda r: str(r.t.environment or "").startswith(HARBOR) and not r.harnesses,
    ),
    # What only notes are about
    "tried_first": Choice("a test of the environment before training", "pre_flight.check_env"),
    "far_environment": Choice(
        "an environment that is not on this computer",
        when=lambda r: str(r.t.environment or "").lower().startswith((OPENENV, VERIFIERS)),
    ),
    "compiled_layers": Choice(
        "compiled layers",
        "engine_args.compile_layers",
        lambda r: r.has_part("compile_layers"),
        False,
    ),
    "fused_lora": Choice(
        "fused LoRA layers", "engine_args.fused_lora", lambda r: r.has_part("fused_lora"), False
    ),
    "second_copy": Choice(
        "a loss that compares with the original",
        when=_second_copy,
        undo="set `training.beta: 0`, or `trainer_args.precompute_ref_log_probs: true` for `dpo`",
    ),
    "fused_kl": Choice(
        "staying close to the original",
        "control.preserve.kl_coef",
        lambda r: r.anchored and (r.kept is None or r.kept.fused is not False),
    ),
    "eager_kl": Choice("training parts or formats its kernel does not know", when=_eager_kl),
    "sleeping_copy": Choice(
        "a vLLM that sleeps while the model learns", "training.vllm_weight_sharing: sleep"
    ),
    "frozen_router": Choice("a frozen expert router", "training.moe_router: freeze"),
}
# The steps that change or pack a model that writes text.
_TEXT_STEPS = "abliterate|convert|rotate|prune_moe|"
_TEXT_STEPS += "|".join(f"quantize_{kind}" for kind in PACKED)
_OPTIONS = {
    # GGUF
    "budget": Choice(
        "a budget that chooses the quantization of each layer",
        when="budgeted",
        undo="remove `target_vram` and `max_kld`",
    ),
    "named_quant": Choice("a quantization named by hand", "quant: not q4_k_m|none"),
    "allocation": Choice("a finished plan for each layer", "allocation"),
    "max_kld": Choice("a limit on how far the answers may move", "max_kld"),
    "no_judge": Choice("no check against the original", "no_judge"),
    "trimmed": Choice(
        "a trimmed vocabulary",
        "trim_vocab",
        lambda x: x.kind == "trim_vocab" or x.options.trim_vocab,
    ),
    "unquantized": Choice(
        "a file in 16 bits",
        "quant",
        lambda x: (
            bool(x.quants)
            and {*x.quants} <= GGUF_UNQUANTIZED_KV
            and not (x.budgeted or x.options.allocation)
        ),
        undo="quantize it (`quant: q4_k_m`)",
    ),
    "given_matrix": Choice(
        "an importance matrix measured before", "imatrix_path", undo="set `imatrix: true` instead"
    ),
    "rotated": Choice("a rotated model", when=lambda x: x.after("rotate")),
    "k_quant": Choice(
        "a GGUF K-quant", "quant", lambda x: x.budgeted or any(map(GGUF_K_QUANT_RE.match, x.quants))
    ),
    "uneven_kv": Choice(
        "different types for keys and values",
        "kv_quant_v",
        lambda x: x.options.kv_quant and x.options.kv_quant_v not in (None, x.options.kv_quant),
    ),
    # Changing, joining and checking weights
    "layer_share": Choice("a share of layers to keep", "full_attn_ratio"),
    "layer_list": Choice("a list of layers to keep", "full_attn_layers"),
    "converts": Choice("`convert`", "kind: convert", undo="leave `convert` out"),
    "rotates": Choice("`rotate`", "kind: rotate", undo="leave `rotate` out"),
    "prunes": Choice("`prune_moe`", "kind: prune_moe", undo="leave `prune_moe` out"),
    "recovers": Choice("`recover_eora`", "kind: recover_eora", undo="leave `recover_eora` out"),
    "fused_heads": Choice(
        "a model that keeps queries, keys and values in one layer", when="model.is_fused_qkv"
    ),
    "draft_heads": Choice("built-in draft heads", when="model.num_nextn_predict_layers"),
    "scores_only": Choice("a model that gives scores and no text", when="model.is_reward_model"),
    "text_step": Choice(
        "a step for models that write text", f"kind: {_TEXT_STEPS}", undo="use one that writes text"
    ),
    "images": Choice("a model that reads pictures", when="model.has_processor"),
    "loses_images": Choice(
        "a file that holds the text model only",
        when=_loses_images,
        undo="export the 16-bit model or the adapter, or a GGUF file with `text_only: true`",
    ),
    "text_only": Choice(
        "a GGUF file of the text model",
        "kind",
        lambda x: x.kind == "quantize_gguf" and (x.options.text_only or x.options.trim_vocab),
        undo="use the 16-bit model where you need pictures",
    ),
    "mlx_check": Choice(
        "a check with MLX",
        "runtime",
        lambda x: x.block.eval_only and "mlx" in (x.options.runtime, x.model.artifact_kind),
        undo="judge a GGUF file",
    ),
    "few_bits": Choice("fewer than 3 bits", when=_few_bits, undo="use 3 bits or more"),
    "unguided": Choice(
        "nothing that says which weights matter", when=_unguided, undo="set `imatrix: true`"
    ),
    "mac_only": Choice(
        "a step for Macs",
        "kind",
        lambda x: "darwin-arm64" in x.block.devices,
        undo="export with `format: gguf`",
    ),
    "linux_only": Choice(
        "a step for Linux",
        "kind",
        lambda x: "linux-x86_64" in x.block.devices,
        undo="export with `format: gguf` or `format: mlx`",
    ),
    # Judging, and editing behavior
    "tested_judge": Choice("a test of the judge", "calibrate_judge"),
    "no_judge_named": Choice(
        "no judge", "judge: none|rule-based|rule_based|heuristic", undo="name one in `judge`"
    ),
    "cleared": Choice("facts cleared for training", "weight_eligible: true"),
    "changing_facts": Choice(
        "facts that change or are restricted",
        "classification: volatile|restricted",
        off="workflow",
    ),
    "topic_edit": Choice("an edit about a topic", "mode: topic", off="refusal"),
    "other_edit": Choice("an edit that is not about a topic", "mode: not topic", off="topic"),
    "refusal_edit": Choice(
        "an edit that removes refusals", "mode: refusal", undo="leave `abliterate` out"
    ),
    "topic_files": Choice(
        "examples of a topic",
        "topic_pos",
        lambda x: x.options.topic_pos or x.options.topic_neg or x.options.eval_topic,
    ),
    "topic_words": Choice(
        "a setting for topics", "protect", lambda x: x.options.protect or x.options.topic_scorer
    ),
    "no_topic": Choice("no examples of it", "topic_pos: none", undo="name them in `topic_pos`"),
    "unprotected": Choice(
        "nothing that protects other behavior", "protect: none", off="safety:harmful"
    ),
    "kept_safety": Choice(
        "training that keeps them",
        when=lambda x: any(s.trains and s.kept and s.kept.safety_anchor for s in x.before),
        undo="train without `preserve_safety`",
    ),
    "head_rotation": Choice(
        "a rotation of each attention head",
        "rotations",
        lambda x: "r2" in (x.options.rotations or ()),
        "[r1]",
    ),
    "merge_plan": Choice(
        "a mergekit plan of your own", "config", lambda x: x.kind == "mergekit" and x.options.config
    ),
    "one_share": Choice("a share for each model", "weight"),
    "qat": Choice("quantization-aware training", when="block_qat"),
    "four_bit": Choice("4-bit weights", when="block_four_bit"),
    "agem": Choice("A-GEM", when=lambda x: x.kind == "agem"),
    "nothing_kept": Choice(
        "nothing that holds the run close to the original",
        when="block_unanchored",
        undo="enable `preserve_kl`, `adaptive_kl`, `safety_anchor`, or a retain block",
    ),
    "fused_kl": Choice("staying close to the original", when=lambda x: x.kind == "fused_kl"),
    "eager_kl": Choice("training parts or formats its kernel does not know", when="block_eager_kl"),
}
CHOICES = {**_MODEL, **_OPTIONS, **_TRAINING}


def choices_of(step: Step) -> dict[str, Choice]:
    """The choices a step made, in the order a sentence should name them."""
    known = {**_MODEL, **(_TRAINING if step.trains else _OPTIONS)}
    return {name: choice for name, choice in known.items() if choice.made(step)}
