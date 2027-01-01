"""Which choices of one step cannot go together, and why."""

from __future__ import annotations

from collections.abc import Container, Iterator, Mapping

from actuator.recipes.compat.choices import CHOICES, choices_of
from actuator.recipes.compat.step import Step
from actuator.recipes.contracts import CompatFinding, refuse, warn

_ON_NVIDIA = "only an NVIDIA GPU runs it"

# One choice, or several with ``|`` between them, those it cannot go with, and the reason. The code
# of a finding is the pair: ``fp8_with_packing``.
CLASHES = {
    # The model, and how its weights are held
    "full_weights + gguf": "packed weights stay as they are",
    "full_weights + four_bit|packed_experts": "only an adapter can train beside 4-bit weights",
    "full_weights + merge_aware|gguf_adapter|adapter_sync": "there is no adapter",
    "full_weights + new_words_beside": "there is no adapter",
    "full_weights + agent_in_turn": "the server wakes up to a new adapter, not to new weights",
    "full_weights + async_kl": "the original is the model without an adapter",
    "full_weights + earlier_adapter": "there is no adapter to go on with",
    "full_weights + specialists": "there is no adapter to initialize from",
    "full_weights + stored_packed": "packed weights stay as they are",
    "full_weights + reroutes": "it teaches the model to refuse through an adapter",
    "fp8 + gguf": "FP8 training needs 16-bit weights",
    "fp8 + four_bit": "it computes from 16-bit weights",
    "fp8 + packing": "packed lengths do not fit its blocks",
    "fp8 + not_sft_or_distill": "its layers were made for those",
    "fp8 + on_policy": "answers need other layers",
    "qat + gguf": "it needs 16-bit weights to learn from",
    "qat + four_bit": "it learns against 16-bit weights",
    "qat + fp8": "each replaces the same layers",
    "gguf + merged": "no 16-bit weights are there",
    "gguf + changing_start": "packed weights stay as they are",
    "gguf + pictures": "the file holds the text model only",
    "gguf + wide_head": "its loss runs in 32 bits already",
    "gguf + asked_unpacked": "such a file trains packed only",
    "asked_packed + not_gguf": "there is nothing packed to train on",
    "gguf + new_words": "packed word vectors cannot grow",
    "four_bit + new_words": "the new rows need 16 bits",
    "four_bit + outside_agent": "the server runs 16-bit weights",
    "four_bit + asynchronous_teachers": "the student's server runs 16-bit weights",
    "held_4bit + served_16bit": "it cannot take 4-bit weights from the training",
    "held_4bit + vllm_16bit": "it reads 4-bit weights only with the package `vllm-bnb-plugin`",
    "lora + qat_full": "the weights that need to learn would stay frozen",
    "lora + new_words_full": "each trains its own part",
    "lora + graft": "GRAFT trains branches of its own",
    "reads_original + changing_start": "without the adapter that part is missing",
    "reads_original + trained_bias": "the bias stays changed when the adapter is off",
    "other_attention + padding_free": "they do not see where one example ends and the next begins",
    "sparse_attention + padding_free": "sparse block masks expect unflattened sequences",
    "sparse_attention + packing": "packed multi-document rows share sparse block boundaries",
    "sparse_attention + mlx": "sparse attention runs on PyTorch FlexAttention/SDPA, not MLX",
    "sparse_attention + unsloth": "Unsloth patches the same attention layers with its own kernels",
    "sparse_attention + one_kv": "MLA models compress keys and values into shared latents",
    "sparse_attention + kv_cache": "both sparse attention and compressed KV cache own the attention backend",
    "sparse_attention + vllm": "vLLM writes dense rollouts while training uses sparse masks",
    "sparse_attention + sharded|deepspeed": "multi-GPU sharded sparse attention is not verified end-to-end",
    "shared_part + trained_router": "it keeps the router frozen",
    "shared_part + vectors": "these models have no experts",
    "merge_aware + four_bit|packed_experts": "merging needs 16-bit weights",
    "merge_aware + dropout": "a merged model has none",
    # Words added to the vocabulary
    "new_words + adapter_only": "an adapter cannot hold new rows",
    "new_words + earlier_adapter": "it knows none of the words",
    "new_words + audits": "the original cannot read them",
    "new_words + graft": "GRAFT keeps the word vectors frozen",
    "new_words_full + own_optimizer": "it keeps word vectors frozen",
    "hashed_words + new_words": "new numbers break the hashes",
    "hashed_words + trimmed": "it gives the words new numbers",
    "found_words + not_bpe": "only parts of words can be joined to new ones",
    # The engine, and where things run
    "unsloth + gguf|fp8|shared_part": "only Actuator's and TRL's trainer have it",
    "unsloth|mlx + new_words|earlier_adapter": "only Actuator's and TRL's trainer have it",
    "other_engine + mlx|unsloth": "only Actuator's and TRL's trainer have it",
    "unsloth|mlx + full_weights": "it trains LoRA adapters only",
    "unsloth|mlx + offload|tables_offloaded|cpu_activations|kv_cache|qat_warmup": (
        "only Actuator's and TRL's trainer have it"
    ),
    "unsloth + packed_experts|words_offloaded": "only Actuator's and TRL's trainer have it",
    "unsloth + liger_layers": "it patches the same layers with its own kernels",
    "unsloth + moved_activations": "it has a way of its own",
    "unsloth + vllm_apart": "it writes answers inside its training process",
    "unsloth + sharded": "it trains with the whole model on each GPU",
    "unsloth + our_qat": "its trainer cannot build it, or its loss breaks",
    "unsloth_qat + not_unsloth": "TorchAO makes no such layers",
    "mlx + gguf|qat|fp8|vllm|limited_memory|trained_router|merge_aware|loop_breaker|abstention": (
        "only the engines on PyTorch have it"
    ),
    "mlx + nf4": "MLX has 4 bits of its own",
    "mlx + shared_part|named_layers": "mlx-lm puts the adapter on every layer",
    "mlx + environment": "it answers one turn of text, and plays nothing",
    "mlx + filter": "answers are tried out with PyTorch",
    "mlx + merge_back": "mergekit runs in PyTorch",
    "mlx + converted": "mlx-lm trains no model of this kind yet",
    "mlx + skills_check|audits|packs|midway_scores": "it scores nothing but its own loss",
    "mlx + best": "it compares no checkpoints and keeps the last adapter",
    "mlx + steered|on_cpu|library_settings": "mlx-lm has nothing for it",
    "mlx + guided|combined_rewards|veto|each_reward|whole_step": (
        "mlx-lm-lora adds rewards up and does no more"
    ),
    "not_a_mac + mlx|mlx_check|mac_only": "MLX runs on Apple silicon only",
    "no_torchao + torchao_qat|linux_only": "TorchAO runs on Linux with an Intel or AMD processor",
    "not_nvidia + four_bit|packed_experts|gguf|unsloth|vllm|sharded|two_servers": _ON_NVIDIA,
    "not_nvidia + offload|tables_offloaded|words_offloaded|cpu_activations": _ON_NVIDIA,
    "not_nvidia + moved_activations|segments|liger|padding_free": _ON_NVIDIA,
    "not_nvidia + small_optimizer|nvidia_device|agent_training|own_optimizer": _ON_NVIDIA,
    "one_card + vllm_beside|two_servers": "each needs a GPU of its own",
    "many_gpus + vllm_in_turn|sleeping_copy": "both use the same single GPU",
    "many_gpus + offload": "it streams one model to one GPU",
    "many_gpus + new_words": "the table is resized on one GPU",
    "many_gpus + one_gpu": "its trainer runs in one process",
    "sharded + small_optimizer": "bitsandbytes cannot read the shards",
    "fsdp_offload + trains_on_one": "it is for several GPUs that share a model",
    "fsdp_offload + liger|chunked_loss": "they read the output layer while it is in main memory",
    "offload + no_checkpointing": "layers are read back twice",
    "offload + vllm_here": "both want the same memory",
    "offload + vllm_in_turn": "both empty the GPU",
    "offload + cpu_activations": "both move the same tensors",
    "cpu_activations + reentrant": "it runs each layer again",
    "graft + vllm|many_gpus|mlx|unsloth|not_nvidia": "it follows single rows on one NVIDIA GPU",
    "graft + packing|padding_free|liger|not_sft_or_grpo": "it follows single rows",
    "own_optimizer + lora|other_dtype": "it trains full bfloat16 weights",
    "own_optimizer + sharded|deepspeed|offload|moved_activations": (
        "it needs every weight on the GPU"
    ),
    "own_optimizer + graft|qat|fp8": "both take over the same layers",
    "own_optimizer + kept_close": "there is no adapter to switch off",
    "own_optimizer + other_method": "its updates were made for those",
    "own_optimizer + agent": "agent runs send adapters to their server",
    "own_optimizer + vllm_in_turn": "its hooks do not outlive the swap",
    "own_optimizer + experts": "it reads flat layers, not stacked experts",
    "unpadded_elsewhere + own_length|float32": "only Actuator's engine cuts and joins them itself",
    "counted_passes + packing": "how many windows the rows fill is not known before",
    "counted_passes + uncounted": "it has no fixed number of examples to pass over",
    # vLLM
    "vllm + gguf": "Actuator gives vLLM 16-bit weights only",
    "vllm + kv_cache": "vLLM keeps a cache of its own",
    "asynchronous + not_grpo_or_mopd": "no other method learns from older answers",
    "vllm_in_turn + not_grpo": "no other method learns from older answers",
    "asynchronous|vllm_in_turn + uncorrected": "the answers are older than the weights",
    "adapter_sync + four_bit": "the server runs 16-bit weights, which are not those that train",
    "vllm_here + bias": "vLLM applies no bias",
    "vllm_here + load_options": "it would load another model",
    "lone_adapter + changing_start|trained_bias|bias|beside_lora": (
        "it adds plain LoRA to the original weights"
    ),
    "merge_aware + adapter_sync": "the server would run base and adapter apart",
    "sharing + no_vllm|vllm_elsewhere|agent|unsloth|mlx|answers_nothing": (
        "vLLM must answer on the training GPU"
    ),
    "one_copy + stored_packed|four_bit|gguf|packed_experts|float32": "vLLM reads plain 16-bit weights",
    "one_copy + more_than_text|experts|hybrid": "it holds one dense text model",
    "one_copy + tables_offloaded|template": "it changes the weights after they are loaded",
    "one_copy + many_gpus": "it is on one GPU",
    "one_copy + qat|wide_head": "both take over the same layers",
    "one_copy + sleeping_vllm": "a sleeping vLLM lets its copy go",
    # Rewards, agents and teachers
    "kv_cache + agent": "the agent asks a server for its answers",
    "outside_agent + examples|reward|environment|tools|agent": (
        "its tasks bring the examples, and a check for each"
    ),
    "container_tasks + reward": "their own tests score them",
    "scores_answers + merge_back": "the original gives no scores to blend with",
    "bundled + writes_text": "it leaves an adapter or a model",
    "vllm_in_turn|streamed_gguf + episodes": "it answers each prompt once",
    "vllm_in_turn|streamed_gguf|asynchronous|agent + best": "it never stops to compare checkpoints",
    "vllm_in_turn|streamed_gguf + adaptive_entropy": "its loss has a fixed entropy term",
    "vllm_in_turn|streamed_gguf + graft": "it keeps no second set of branches",
    "streamed_gguf + each_reward": "it adds rewards up first",
    "streamed_gguf + sampling": "it samples by temperature only",
    "streamed_gguf + kv_cache": "it has a cache of its own",
    "streamed_gguf + midway_scores": "it has no pause for it",
    "each_reward + vllm_beside|vllm_in_turn": "answers are scored one group at a time",
    "each_reward + unscaled": "one scales what the other leaves as it is",
    "whole_step + vllm_beside|agent": "each group is scored as it arrives",
    "shaped + group_judge": "a ranking says who is better, not by how much",
    "agem + grpo": "it projects one gradient, and GRPO mixes several",
    "agem + nothing_kept": "it needs a second goal to protect",
    "episodes|verifiers + filter": "each prompt is answered once",
    "finished_examples + live_runs": "there is nothing to learn from yet",
    "outside_agent + mlx|not_beside": "the agent asks a vLLM server",
    "agent_in_turn + resumed": "the optimizer's state is not kept between turns",
    "asynchronous_teachers + teachers_unnamed": "it would not find the teachers' servers",
    "asynchronous_teachers + not_beside": "the student answers while it trains",
    "given_answers + vllm|vllm_in_turn|asynchronous": "there are no answers to write",
    "on_policy + answers_weight": "there are no given answers",
    "on_policy + moved_activations": "its trainer has no such setting",
    "given_answers + many_teachers": "one teacher wrote the answers",
    "given_answers + specialists": "it is the start for its own answers",
    "reward + answered": "the answers in the rows already say what is right",
    "reward + judged_by_itself": "it would say only that training worked on its own score",
    "teaches_vectors + not_gist": "only `gist` learns from a teacher",
    "shown_pictures + not_sft": "only `sft` reads them",
    "shown_pictures + padding_free": "TRL has no such way for them",
    "many_teachers + sharded": "every teacher shares the student's GPU",
    "many_teachers + pictures": "teachers may read pictures differently",
    "average_teacher + beside_lora|trained_bias": "the average is a second LoRA adapter",
    "tilt + single_tokens": "it shifts the scores of all words",
    "own_loop + strict_check": "that check reads the written files as a text model",
    # Changing, joining, packing and judging a model
    "hybrid + converts": "it makes one of a model with full attention",
    "experts + converts": "it knows no expert layers",
    "images + converts": "it writes the text model only",
    "experts + recovers": "it repairs plain layers, not stacked experts",
    "dense + prunes": "there are no experts to remove",
    "fused_heads + rotates": "it turns each of them by itself",
    "one_kv + uneven_kv": "there is one type for both",
    "one_kv + head_rotation": "its heads cannot be turned one by one",
    "scores_only + text_step": "its scores would be lost",
    "images + loses_images": "it could not read pictures any more",
    "budget + named_quant|allocation": "only one of them can choose",
    "max_kld + no_judge": "only that check can measure it",
    "trimmed + unquantized": "it cuts the rows of a quantized file",
    "given_matrix + rotated": "the rotation moves what it measured",
    "layer_share + layer_list": "both say which layers stay",
    "merge_plan + one_share": "the plan holds the shares",
    "tested_judge + no_judge_named": "there is nothing to test",
    "cleared + changing_facts": "a model cannot unlearn them when they change",
    "topic_files|topic_words + other_edit": "nothing would read that",
    "topic_edit + no_topic": "it cannot find the topic without them",
}
# Pairs that work, where the run differs from what a user would expect.
NOTES = {
    "fresh_start + rarely_right": "it learns from what it gets right, and that is next to nothing",
    "own_optimizer + compiled_layers": (
        "Actuator turns compiling off, because the optimizer listens inside each layer"
    ),
    "own_optimizer + liger": "Actuator keeps Liger's loss away from the frozen output layer",
    "full_weights + second_copy": "Actuator keeps a second full copy of the model in GPU memory",
    "fused_kl + eager_kl": "Actuator compares all words at once, which takes more memory",
    "sleeping_copy + segments": (
        "Actuator turns the segments off, because vLLM could not give memory back"
    ),
    "merge_aware + fused_lora": (
        "Actuator turns the fused layers off, and training runs a little slower"
    ),
    "frozen_router + dense": "there are no experts, so it changes nothing",
    "shaped + episode_norm": "the length of an answer then counts twice",
    "group_judge + by_rule": (
        "the rule already says which answers are right, so the judge adds cost and noise"
    ),
    "copied_runs + better_harness": (
        "the runs come from the program as it was, and copying them often makes a model worse"
    ),
    "tried_first + far_environment": (
        "it can test only how answers are scored, not what runs elsewhere"
    ),
    "converts + not_nvidia": "it is very slow there",
    "rotates + draft_heads": "they no longer fit the model after it",
    "images + text_only": "the file cannot read pictures",
    "few_bits + unguided": "such a file often loses much of its quality",
    "topic_edit + unprotected": "nearby topics can change too",
    "refusal_edit + kept_safety": "one step undoes what the other was for",
    "rotated + k_quant": "no measurement shows that a rotation makes these better",
    "sparse_attention + not_nvidia": "without NVIDIA GPU, sparse attention uses exact masked-SDPA fallback",
}
# Pairs that work, but not so surely that Actuator would choose them itself.
DOUBTS = {
    "mlx + liger|padding_free|segments|moved_activations": "MLX has nothing for it",
    "vllm_beside + played_in_step": "those are played as each batch is written",
    "liger + scaled_output": "Liger's scores are exact only without such a scale",
    "padding_free + unread_rows": "TRL has no such way for pictures",
}
# Rows whose question is asked somewhere else too: by the module that does the work, or by a page.
_CODES = {
    "not_a_mac + mlx|mlx_check|mac_only": "hardware_mlx_requires_apple_silicon",
    "no_torchao + torchao_qat|linux_only": "engine_unavailable",
    "mlx + converted": "mlx_model_type_unsupported",
    "found_words + not_bpe": "vocab_adapt_non_bpe_tokenizer",
    "scores_only + text_step": "model_unsupported",
    "images + loses_images": "vlm_text_only_export",
    "trimmed + unquantized": "vocab_trim_after_quantization",
    "cleared + changing_facts": "volatile_not_weight_eligible",
    "refusal_edit + kept_safety": "goal_conflict_preserve_safety_refusal",
}


def clashes(step: Step) -> Iterator[CompatFinding]:
    """The choices this step made that cannot go together, or do so at a price."""
    made = choices_of(step)
    tables = [(CLASHES, "cannot work with", refuse), (NOTES, "beside", warn)]
    tables += [(DOUBTS, "beside", warn)] if step.asked.chooses else []
    for table, joined, say in tables:
        for one, other, pair in _met(table, made):
            sides = made[other], made[one]
            said = f"{sides[1].name(step)} {joined} {sides[0].name(step)}: {table[pair]}."
            ways = ", or ".join(side.way_out for side in sides if side.way_out)
            buttons = (side.button for side in sides if side.button)
            code = _CODES.get(pair, f"{one}_with_{other}")
            gives_way = {
                side.key: f"it cannot go with {against.said}: {table[pair]}"
                for side, against in (sides, sides[::-1])
                if side.key and not side.undo and table is not NOTES
            }
            facts = {"choices": [one, other], "gives_way": gives_way}
            yield say(code, _sentence(said), _sentence(f"{ways}."), *buttons, **facts)


def _met(table: Mapping[str, str], made: Container[str]) -> Iterator[tuple[str, str, str]]:
    """The two choices of each row of which both were made, and the row."""
    for pair in table:
        firsts, others = (side.split("|") for side in pair.split(" + "))
        for one in filter(made.__contains__, firsts):
            yield from ((one, other, pair) for other in others if other in made)


def _sentence(said: str) -> str:
    return said[0].upper() + said[1:]


def reasons_against(name: str, step: Step) -> list[str]:
    """Why a run could not make the choice ``name`` beside the ones it made."""
    others = {other for other, choice in CHOICES.items() if choice.made(step)} - {name}
    met = _met(CLASHES, {name, *others})
    against = (({one, other} - {name}, pair) for one, other, pair in met if name in (one, other))
    return [f"{CHOICES[other].said}: {CLASHES[pair]}" for (other,), pair in against]
