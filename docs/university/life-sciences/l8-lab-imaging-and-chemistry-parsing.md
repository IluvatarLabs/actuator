# Lab Imaging, Reaction Schemes, Single-Cell & Scientific Agents

*Actuator University — Scientific AI & Life Sciences Track · [Back to Life Sciences Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/05-vision-sft-gemma4.ipynb)

---

## 1. The Outcome

Extend Actuator's Vision QLoRA, causal LM, and `harbor:` containerized RL stack across four frontier wet-lab and computational-biology workflows — noting clearly which custom model formats need a quick smoke check first and which external benchmarks require self-registration:

1. **Lab-Image Visual Reasoning (Handshake VIALS Pattern):** Vision QLoRA on gels, Western blots, flow-cytometry plots, and culture plates paired with a chart-reading retention canary.
2. **Chemical Reaction-Diagram Parsing (Terray Detector + VLM Pattern):** Externalize spatial localization to a detector (`MolYOLO` numbered bounding boxes) so a fine-tuned VLM outputs clean structured JSON `{reactants, conditions, products}`.
3. **Single-Cell Perturbation Adaptation (`google/cellgemma-e4b`, Apache-2.0):** Non-conversational causal LM predicting residual differentially expressed genes (requires a custom non-chat turn format with `add_special_tokens=False` — run a 5-step smoke check before full training).
4. **Causal Biobank & Scientific Terminal Agents (`DrugTargetWorld` & `Terminal-Bench-Science`):** Containerized Harbor agents gated by the 3-check verifier audit (`reference=1.0`, `empty=0.0`, `known_wrong=0.0`).

---

## 2. Quick Start

### Workflow A — Lab-Image VQA or Detector-Boxed Chemistry Schemes (Vision QLoRA)

```bash
# 1. Validate grouped splits strictly by study, plate batch, or document source (zero random row splits!)
actuator data validate lab_imaging_dataset.jsonl \
  --group-by study_id \
  --model Qwen/Qwen2.5-VL-7B-Instruct

actuator data split lab_imaging_dataset.jsonl \
  --group-by study_id \
  --out splits/lab_imaging

# 2. Preview and train Vision QLoRA SFT (swap --model google/gemma-4-E2B-it on 15 GB GPUs)
actuator train splits/lab_imaging/train.jsonl \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --low-memory \
  --out runs/lab-imaging-vl-7b \
  --dry-run

actuator train splits/lab_imaging/train.jsonl \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --low-memory \
  --out runs/lab-imaging-vl-7b

actuator explain runs/lab-imaging-vl-7b --plain
```

### Workflow B — Scientific Harbor Agent RL Canary (`harbor:<tasks>`, Linux + Docker 28+)

```bash
# 1. Verify Harbor RL recipe on a Linux workstation with Docker Engine 28+ and 2x 24 GB+ GPUs
actuator run recipes/catalog/rl/grpo-harbor-coding-agent.yaml --dry-run

# 2. Run a 75-step QLoRA GRPO canary ONLY after passing the 3-check verifier audit:
#    reference_solution == 1.0, empty_output == 0.0, AND known_wrong_output == 0.0
actuator train harbor:./my_science_harbor_tasks \
  --model Qwen/Qwen3-8B \
  --low-memory \
  --steps 75 \
  --out runs/sci-harbor-canary

actuator explain runs/sci-harbor-canary --plain
```

---

## 3. Domain Mechanics, Datasets & License Hygiene

| Workflow | Source / Model | License | Access & Readiness Status |
| --- | --- | --- | --- |
| **Lab-Image VQA (Gels, Blots, Flow Cytometry, Plates)** | Your lab images; external checks `MicroVQA` and `futurehouse/lab-bench` (`FigQA`) | Verify upstream licenses (`LAB-Bench`: **CC-BY-SA-4.0**) | **Download yourself** for external eval; Vision QLoRA works in Actuator today (`vision/qwen2.5-vl-7b-qlora`, `vision/qwen3.5-4b-vision-qlora`, `vision/gemma4-e2b-vision-qlora`). |
| **Chemical Reaction-Scheme Parsing** | Open USPTO patent schemes + numbered detector bounding boxes (avoid commercial Pistachio) | Verify `RxnCaption-15k` / `RxnScribe` / `ChemSema` licenses before use | Works in Actuator Vision QLoRA today once detector boxes are stamped on input images. |
| **Single-Cell Perturbation LM** | `google/cellgemma-e4b` (Gemma 4 E4B + 20K single-token HGNC gene symbols) | **Apache-2.0** | **Experimental non-chat format:** uses a strictly non-conversational fixed turn format (`add_special_tokens=False`, no system prompt) and Gemma 4 PLE embeddings. Run a 5-step smoke check on your target setup before committing to a full run; always benchmark against mean-shift + **SCAPE** cell-count sampling calibration. |
| **Causal Biobank Target Discovery *(Register yourself)*** | `DrugTargetWorld` (60 Harbor tasks built on sealed structural causal models with 10 explicit causal traps: confounding, collider bias, reverse causation, batch effects, unit mixing) | Tabular/omics shards MIT; **HF repo click-through gated behind ACDC cardiac MRI terms** (345 GB total) | **Download / register yourself**; workstation/cluster-class storage & compute. |
| **Scientific Terminal Agents *(Download yourself)*** | `Terminal-Bench-Science` (70 containerized scientific workflow tasks) | Verify upstream license on release repo | **Download yourself** for external held-out agent evaluation (Linux + Docker 28+). |

### Key Lessons From Each Pattern

1. **Handshake VIALS Lab-Image VQA:** Post-training a VLM on wet-lab figures (gels, blots, flow cytometry, culture plates) drove strong domain gains (+15pp on gels/blots, −18.7% tokens) while transferring to `LAB-Bench FigQA` and `MicroVQA` with **zero chart-reading regression** — because training used a fast decision grader during RL while reserving a separate independent frontier judge + chart-reading canary for held-out evaluation. Always split strictly by `--group-by study_id` (or plate/instrument batch) and track normal-control false alarms separately.
2. **Terray Detector + VLM Reaction-Scheme Parsing:** Asking a single VLM to both localize tiny molecular diagrams *and* infer arrow topology performs poorly. Externalizing localization to `MolYOLO` (stamping numbered boxes onto each scheme) lets Vision QLoRA focus purely on structured JSON `{reactants, conditions, products}` referencing box IDs (+48.8 to +54.1 HybridMatch F1 over base). Watch for **synthetic saturation**: gains plateau past ~5,000 synthetic schemes unless you expand visual template diversity. Always report **both oracle-box F1 and detector-box F1**, and both SoftMatch and strict HybridMatch.
3. **Single-Cell `CellGemma-E4B` (Non-Chat Format):** Unlike graph or diffusion bio-foundation models, `CellGemma-E4B` is an Apache-2.0 `AutoModelForCausalLM` predicting residual DEGs over mean-shift — making it a promising causal-LM target once you confirm its strict non-conversational turn format (`add_special_tokens=False`) in a short smoke check. Never skip the mean-shift baseline or SCAPE sampling-calibration check (fewer cells mimic stronger perturbation effects).
4. **Harbor Causal & Scientific Terminal Agents (`DrugTargetWorld`, `Terminal-Bench-Science`):** Open 8B–30B models frequently score 1–7/100 on sealed causal traps (confounding, collider bias, reverse causation, unit mixing). Before spending GPU hours on Harbor RL, enforce the **3-Check Verifier Audit** (`reference == 1.0`, `empty == 0.0`, `known_wrong == 0.0` — built into `actuator data build` for concept RL tasks and `actuator/harness/hygiene.py` for Harbor suites) plus `actuator data filter` to drop 0/8 and 8/8 tasks.

---

## 4. Where It Loses

- **Random row splitting on lab figures or patent pages:** Leaks identical microscope illumination, gel background, or patent fonts across train and test. Always enforce `--group-by`.
- **Tiny illegible subscripts or lane ladders:** Aggressive visual downsampling blurs gel ladder sizes and reagent concentrations; inspect native patch resolution first.
- **Unverified non-chat architectures (`CellGemma-E4B`):** Never assume a custom non-conversational causal LM works through chat-template SFT without a verified load + forward/backward test.

---

## 5. Paste Into Your Coding Agent

```text
Load SKILL.md and prepare a leak-free lab-imaging or reaction-scheme Vision QLoRA workflow:
1. Run `actuator doctor --json` to confirm GPU VRAM and installed extras.
2. Audit ./lab_imaging.jsonl with `actuator data validate --group-by study_id --model Qwen/Qwen2.5-VL-7B-Instruct` and refuse random row splitting.
3. Split strictly by group (`actuator data split --group-by study_id --out splits/lab_imaging`) and confirm 0 cross-split group overlap.
4. Preview `actuator train splits/lab_imaging/train.jsonl --model Qwen/Qwen2.5-VL-7B-Instruct --low-memory --out runs/lab-imaging-vl-7b --dry-run` and wait for approval before training.
5. Report held-out visual accuracy, normal-control false-alarm rate, chart-reading canary retention, and (for reaction schemes) both oracle-box and detector-box HybridMatch JSON F1.
```

---

## 6. What to Check in Your Verdict

| Workflow | Key Output Artifact | What Good Looks Like |
| --- | --- | --- |
| **Lab-Image VQA Vision QLoRA (`vision/qwen2.5-vl-7b-qlora`)** | `receipt.json` / `actuator explain --plain` | Higher held-out visual accuracy with zero study/plate leakage, low normal-control false-alarm rate, and intact chart-reading canary |
| **Detector + VLM Reaction-Scheme JSON** | `receipt.json` + JSON schema checker | Both oracle-box and detector-box HybridMatch F1 improve over the untouched base VLM on unseen patent/scheme families |
| **`google/cellgemma-e4b` Non-Chat Causal LM SFT** | 5-step smoke check + SCAPE comparison | Non-chat tokenization (`add_special_tokens=False`) loads cleanly and beats the mean-shift baseline under cell-count-matched evaluation |
| **`DrugTargetWorld` / `Terminal-Bench-Science` Harbor Agents** | `receipt.json` + verifier audit | All tasks pass the 3-check audit (`reference=1.0`, `empty=0.0`, `known_wrong=0.0`) and held-out pass rate rises without container infra errors |
