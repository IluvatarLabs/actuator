// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// The blocks' compatibility check (`recipes/compat.py`) says each finding in the command line's
// words (flags, recipe keys). The screens say it by its code, in their own words; a code not here
// keeps the check's own sentence, which is true if not plain.

import { formatBytes, plural } from "./strings";
import { settingWords } from "./settings";
import type { CompatFinding, CompatReport, RefusalRecord, RemedyItem } from "./types";

const KEEP = settingWords("preserve_kl");
const ADAPT = settingWords("adaptive_kl");
const PROTECT = settingWords("agem");

/** Each finding by its code: the sentence, and the changes the screens can make for it. */
const FINDINGS: Record<string, { says: string; remedies?: RemedyItem[] }> = {
  agem_without_retain_anchor: {
    says: `${PROTECT} works together with ${KEEP} or ${ADAPT}: give one of them a value, or turn it off.`,
    // The hold the catalog's own recipes pair with it (`recipes/catalog/compress/`: `kl_coef: 0.05`
    // beside `project_conflicts: true`), first, as what the person asked for; then turning it off.
    remedies: [{ set: { preserve_kl: 0.05 } }, { set: { agem: false } }],
  },
  qlora_qat_incompatible: {
    says: "Training for a smaller saved file needs the model at full precision, so it cannot also load the model in 4-bit.",
  },
  vlm_text_only_export: {
    says: "This model reads pictures, and this kind of file holds a text model only. Save the adapter or the whole model instead.",
  },
  hardware_mlx_requires_apple_silicon: {
    says: "The Mac engine and its files work only on a Mac with Apple silicon, and this computer is not one.",
  },
  hardware_nf4_requires_cuda: {
    says: "Loading the model in 4-bit this way needs an NVIDIA graphics card, and this computer has none.",
  },
  hardware_ada_required: {
    says: "This format needs an NVIDIA graphics card of the RTX 40 series (Ada) or newer, and this computer has none.",
  },
  hardware_blackwell_required: {
    says: "This format needs an NVIDIA graphics card of the newest (Blackwell) generation, and this computer has none.",
  },
  fused_kl_eager_fallback: {
    says: `With these settings, ${KEEP.toLowerCase()} takes more memory than usual: its leaner way needs an adapter trained in bfloat16 on an NVIDIA graphics card.`,
  },
  sub3bit_without_imatrix: {
    says: "A file under 3 bits a weight loses much of its quality unless it is tuned on the run's examples. A file sized to fit is tuned on them.",
  },
  dynamic_budget_requires_gguf: { says: "Sizing a file to fit memory works for GGUF files only." },
  multi_quant_with_dynamic_budget: { says: "A file sized to fit is one file, so it takes one type at most." },
  moe_prune_dense_model: { says: "Keeping fewer experts works only on a Mixture-of-Experts model, and this model is not one." },
  moe_prune_non_uniform: { says: "Every layer must keep the same number of experts for Ollama and llama.cpp to run it." },
  moe_prune_below_active: { says: "It must keep at least as many experts as it uses for each token." },
  moe_prune_exceeds_total: { says: "It cannot keep more experts than the model has." },
  mlp_slice_unsupported_arch: { says: "Ollama and llama.cpp cannot run this model with narrower layers." },
  custom_runtime_required: { says: "This cut makes a file that Ollama and llama.cpp cannot run as they are." },
  vocab_trim_requires_gguf: { says: "Trimming unused words works on GGUF files only." },
  vocab_trim_after_quantization: { says: "Unused words are trimmed from a file made smaller, never from a full-size one." },
  vocab_trim_hashed_ple: { says: "This model's unused words cannot be trimmed: it looks words up by their numbers inside its layers." },
  gguf_requires_lora: {
    says: "Packed GGUF training requires a LoRA adapter; full fine-tuning is not supported on quantized GGUF weights.",
    remedies: [{ set: { full_finetuning: false } }],
  },
  gguf_fp8_incompatible: {
    says: "FP8 training requires 16-bit base weights and cannot be combined with a packed GGUF model.",
  },
  gguf_qat_incompatible: {
    says: "Quantization-aware training requires 16-bit base weights and cannot be combined with a packed GGUF model.",
  },
  gguf_merged_export_incompatible: {
    says: "Saving a merged 16-bit model is not available when training on a packed GGUF base. Save a GGUF LoRA adapter or standard adapter instead.",
    remedies: [{ set: { export: "lora-gguf" } }, { set: { export: "adapter" } }],
  },
  gguf_mutating_lora_init_incompatible: {
    says: "Base-mutating LoRA initialization cannot run on frozen packed GGUF base weights. Use standard LoRA initialization.",
  },
  offload_layers_requires_grad_ckpt: {
    says: "Layer offloading requires gradient checkpointing to stay enabled so streamed layers compute exact gradients.",
    remedies: [{ set: { gradient_checkpointing: true } }, { set: { offload_layers: "none" } }],
  },
  offload_layers_fsdp_incompatible: {
    says: "Layer offloading streams layers on a single GPU and cannot be combined with multi-GPU FSDP2 sharding.",
    remedies: [{ set: { offload_layers: "none" } }],
  },
  vllm_weight_sharing_scope_incompatible: {
    says: "Single-GPU vLLM weight sharing applies only to single-GPU colocated GRPO, SDPO, or on-policy distillation. Turn it off for this run.",
    remedies: [{ set: { vllm_weight_sharing: "none" } }],
  },
  vllm_weight_sharing_shared_incompatible: {
    says: "Zero-copy vLLM weight sharing works on single-GPU full-weight dense text models in 16-bit precision without LoRA, quantization, custom chat templates, Engram offload, QAT, or FP8. Switch to sleep mode or turn it off.",
    remedies: [{ set: { vllm_weight_sharing: "sleep" } }, { set: { vllm_weight_sharing: "none" } }],
  },
  vllm_weight_sharing_sleep_disables_expandable_segments: {
    says: "Sleep mode for fast rollouts conflicts with expandable GPU memory segments, so Actuator turns expandable segments off automatically for this run.",
    remedies: [{ set: { expandable_segments: false } }],
  },
  custom_optim_weights_or_hardware_incompatible: {
    says: "This low-memory full-weight optimizer requires full 16-bit (bfloat16) weights on an NVIDIA Ampere or newer GPU without LoRA or 4-bit quantization. Switch to the standard optimizer or remove LoRA and quantization.",
    remedies: [{ set: { optim: "adamw_torch" } }],
  },
  custom_optim_distributed_or_offload_incompatible: {
    says: "This low-memory full-weight optimizer runs on a single NVIDIA GPU without multi-GPU sharding, layer streaming, or activation offloading. Train on one GPU or switch to the standard optimizer.",
    remedies: [{ set: { gpus: 1 } }, { set: { optim: "adamw_torch" } }],
  },
  custom_optim_wrapper_or_control_incompatible: {
    says: "This low-memory full-weight optimizer cannot combine with GRAFT, QAT, FP8, A-GEM, or adapter-toggling forgetting hooks. Turn those off or use the standard optimizer.",
    remedies: [{ set: { optim: "adamw_torch" } }],
  },
  custom_optim_method_unsupported: {
    says: "This low-memory full-weight optimizer supports SFT, GRPO, ORPO, and DPO runs only. Switch to the standard optimizer for this training method.",
    remedies: [{ set: { optim: "adamw_torch" } }],
  },
  custom_optim_harness_unsupported: {
    says: "This low-memory full-weight optimizer does not support external agent-harness runs. Switch to the standard optimizer for harness GRPO.",
    remedies: [{ set: { optim: "adamw_torch" } }],
  },
  custom_optim_moe_unsupported: {
    says: "This low-memory full-weight optimizer works on dense models and does not support mixture-of-experts models. Use LoRA or the standard optimizer instead.",
    remedies: [{ set: { optim: "adamw_torch" } }],
  },
  actgra_ref_model_double_vram_warning: {
    says: "Without LoRA, a live reference model keeps a second full copy of the model in GPU memory (about 2x weight VRAM). Set beta to 0 for GRPO, or precompute reference scores for DPO, to fit on a 24-32 GB GPU.",
  },
  custom_optim_disables_compile_layers: {
    says: "To keep ActGRA's low-memory hooks safe, Actuator turns off layer compilation while keeping attention, norm, and fused loss speed-ups active.",
  },
  custom_optim_guards_liger_kernel: {
    says: "Actuator guards Liger's loss kernel when using ActGRA so the frozen output layer never errors.",
    remedies: [{ set: { use_liger_kernel: false } }],
  },
};

/** A finding in the screens' words; the check's own sentence where its code has none. */
export function findingSays(finding: Pick<CompatFinding, "code" | "message">): string {
  return FINDINGS[finding.code]?.says ?? finding.message;
}

/** What a report says beside a plan that can start: its findings that do not stop it (a slower or
 * costlier way, an order the run keeps), each once, in the screens' words. */
export function compatNotes(report: CompatReport | null | undefined): string[] {
  if (!report) return [];
  const said = report.findings
    .filter((f) => {
      const level = f.state ?? f.level;
      return !f.blocking && (level === "degraded" || level === "ordered");
    })
    .map(findingSays);
  return Array.from(new Set(said));
}

function isFinding(value: unknown): value is CompatFinding {
  return Boolean(value) && typeof value === "object" && typeof (value as { code?: unknown }).code === "string";
}

/** A refusal the compatibility check made (its blocking findings in `facts.findings`), or one of
 * the sizing's own (`budget_infeasible`, `kld_target_unmet`, trimming's tokenizer), in the screens' words, with the
 * changes the screens can make for it; null for any other refusal, or one whose findings have no
 * words here. */
export function compatRefusal(record: RefusalRecord): { plain: string; remedies: RemedyItem[] } | null {
  if (record.code === "budget_infeasible") return budgetWords(record);
  if (record.code === "kld_target_unmet") return floorWords(record);
  if (record.code === "incompatible_block" && typeof record.facts?.tokenizer_model === "string")
    return {
      plain: "This model's file keeps its words in a form that trimming cannot read, so its unused words cannot be trimmed. Export it again with Trim unused words off.",
      remedies: [{ set: { trim_vocab: false } }],
    };
  const findings = record.facts?.findings;
  if (!Array.isArray(findings) || findings.length === 0 || !findings.every(isFinding)) return null;
  if (!findings.every((f) => FINDINGS[f.code])) return null;
  const plain = Array.from(new Set(findings.map((f) => FINDINGS[f.code].says))).join(" ");
  return { plain, remedies: findings.flatMap((f) => FINDINGS[f.code].remedies ?? []) };
}

/** The sizing's refusal (`dynamic_gguf._budget_infeasible_refusal`): even the smallest file it
 * makes of this model, with its conversations, needs more than the memory asked for. */
function budgetWords(record: RefusalRecord): { plain: string; remedies: RemedyItem[] } {
  const facts = record.facts || {};
  const need = typeof facts.min_bytes === "number" ? facts.min_bytes : null;
  const asked = typeof facts.target_bytes === "number" ? facts.target_bytes : null;
  const context = typeof facts.context === "number" ? facts.context : null;
  const plain =
    need !== null && asked !== null
      ? `Even the smallest file of this model${context ? `, with room for conversations of ${plural(context, "token")},` : ""} needs about ${formatBytes(need)}, more than the ${formatBytes(asked)} chosen. Choose more memory, shorter conversations, or a smaller model.`
      : "This model does not fit in the memory chosen, even as its smallest file. Choose more memory, shorter conversations, or a smaller model.";
  return { plain, remedies: record.remedies || [] };
}

/** The quality floor's refusal (`dynamic_gguf.search_max_kld`): no file within the memory it may
 * take stays as close to the full-size model as asked. */
function floorWords(record: RefusalRecord): { plain: string; remedies: RemedyItem[] } {
  const facts = record.facts || {};
  const floor = typeof facts.max_kld === "number" ? facts.max_kld : null;
  const best = typeof facts.best_kld === "number" ? facts.best_kld : null;
  const within = typeof facts.target_vram_bytes === "number" ? facts.target_vram_bytes : null;
  const plain =
    floor !== null
      ? `No file${within !== null ? ` within ${formatBytes(within)}` : ""} stays within the quality floor of ${floor}${best !== null ? `: the closest came to ${Number(best.toFixed(4))}` : ""}. Allow a looser floor, or choose more memory.`
      : "No file stays as close to the full-size model as the quality floor asks. Allow a looser floor, or choose more memory.";
  return { plain, remedies: record.remedies || [] };
}
