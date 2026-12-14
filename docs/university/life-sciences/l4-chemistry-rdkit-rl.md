# Chemistry & Molecular Design with RDKit Rewards

*Actuator University — Scientific AI & Life Sciences Track · [Back to Life Sciences Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/07-grpo-reasoning-gsm8k.ipynb)

---

## What You Will Build

General language models frequently emit chemically impossible SMILES strings (broken ring closures, violated carbon valences), miss physicochemical bounds like molecular weight or `LogP`, or fail to balance atoms and net charge across a chemical reaction.

In this guide you will train `Qwen/Qwen3-4B` with **GRPO against Actuator's deterministic RDKit verifier (`env:sci-chem`)**:

1. Install the `[science]` extra (RDKit) — if RDKit is missing, `env:sci-chem` refuses loudly with a clear install command rather than silently returning zero reward.
2. Run `science/sci-chem-grpo` to verify SMILES canonicalization, molecular formula / exact mass constraints, physicochemical descriptor windows (`MW`, `LogP`, `TPSA`, `HBD`, `HBA`, `QED`, `rotatable_bonds`, `aromatic_rings`), SMARTS substructure inclusion/exclusion, and exact atom + net-charge reaction stoichiometry.
3. Evaluate generalization on strictly unseen chemistry prompts from **`futurehouse/ether0-benchmark` (CC-BY-4.0)** plus `--canary science`.

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Chemistry Evaluation Benchmark** | `futurehouse/ether0-benchmark` | **CC-BY-4.0** | Unseen molecular reasoning & design evaluation benchmark (keep test items out of training) |
| **Deterministic RDKit Verifier** | Built-in `env:sci-chem` (`[science]` extra) | Apache-2.0 | Exact RDKit SMILES, descriptor, SMARTS, and reaction stoichiometry reward |
| **Base Model & Starter Recipe** | `Qwen/Qwen3-4B` · `science/sci-chem-grpo` | Apache-2.0 | 12–16 GB GPU QLoRA GRPO chemistry recipe |

---

## Step 1: Install RDKit (`[science]` Extra) and Preview the Recipe

```bash
uv pip install "actuator-train[cuda,rl,science]"

actuator recipes fetch science/sci-chem-grpo --out my-sci-chem-grpo.yaml
actuator run my-sci-chem-grpo.yaml --dry-run
```

---

## Step 2: Train GRPO With RDKit-Checked Rewards

Run the catalog recipe directly on built-in `env:sci-chem` tasks:

```bash
actuator run my-sci-chem-grpo.yaml
```

Or bring your own medicinal-chemistry or reaction-balancing JSONL (`my_molecules.jsonl`) — first filtering out prompts the base model already solves 8/8 times or 0/8 times:

```bash
actuator data filter my_molecules.jsonl \
  --model Qwen/Qwen3-4B \
  --reward env:sci-chem \
  --out filtered_molecules.jsonl

actuator train filtered_molecules.jsonl \
  --model Qwen/Qwen3-4B \
  --reward env:sci-chem \
  --low-memory \
  --canary science \
  --out runs/sci-chem-custom-grpo
```

> **Why `env:sci-chem` beats text-matching:** Two completely different SMILES strings can represent the exact same molecule, and a single misplaced character can violate valence. RDKit canonicalizes valid molecules, checks exact substructure SMARTS patterns, and verifies full atom-by-atom and charge conservation on reactions (`A.B>>C.D`).

---

## Step 3: Inspect the Verdict and Evaluate on Unseen `ether0-benchmark`

```bash
# 1. Plain-English Before/After Verdict on held-out chemistry tasks
actuator explain runs/sci-chem-grpo --plain

# 2. Evaluate against strictly unseen futurehouse/ether0-benchmark tasks
actuator eval runs/sci-chem-grpo/export-adapter \
  --against Qwen/Qwen3-4B \
  --data path/to/ether0_eval.jsonl \
  --out runs/sci-chem-ether0-eval

# 3. Optional: inspect what changed inside the model before/after RL
actuator diff runs/sci-chem-grpo/export-adapter --against Qwen/Qwen3-4B
```

Watch three concrete checks:
- **Valid SMILES rate:** Did syntactically and chemically valid RDKit parses increase significantly?
- **Constraint satisfaction:** Did multi-constraint descriptor & SMARTS pass rates improve without collapsing molecular diversity?
- **General scientific retention (`--canary science`):** Confirm chemistry RL did not degrade units, reasoning, or formatting.

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and train an RDKit-verified chemistry model using `env:sci-chem`:
1. Run `actuator doctor --json` and confirm the `[science]` extra (RDKit) is installed.
2. Fetch `science/sci-chem-grpo`, run `actuator validate --json` and `actuator run --dry-run`, then train GRPO with `--canary science`.
3. Run `actuator explain --json` to inspect held-out SMILES validity, descriptor constraint satisfaction, and stoichiometry accuracy, then evaluate against unseen `futurehouse/ether0-benchmark` items (kept strictly out of training).
```

---

## What to Check in Your Verdict

Inspect `runs/sci-chem-grpo/receipt.json` and `runs/sci-chem-ether0-eval/receipt.json` with `actuator explain --plain` before exporting your chemistry specialist:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **Valid RDKit SMILES rate** | `runs/sci-chem-grpo/receipt.json` | Chemically valid, canonicalizable SMILES rate increases cleanly over untouched `Qwen/Qwen3-4B` |
| **Multi-constraint & stoichiometry reward** | `runs/sci-chem-grpo/receipt.json` (`env:sci-chem`) | Descriptor windows (`MW`, `LogP`, `TPSA`, `QED`), SMARTS substructures, and atom/charge reaction balances pass without collapsing molecular diversity |
| **Unseen `ether0-benchmark` score** | `runs/sci-chem-ether0-eval/receipt.json` | Gains hold on strictly unseen chemistry design and reasoning tasks never seen during training |
| **Scientific canary retention** | `receipt.json` (`--canary science`) | Broader scientific reasoning, units, and formatting remain intact after chemistry RL |

---

## Next Steps

- Have experimental binding, potency, or expression measurements for candidate molecules or variants? Jump to **[Rank Your Assay's Variants](l7-assay-variant-ranking.md)**.
- Working on calibrated biomedical multiple-choice reasoning? Continue to **[A Biomedical Decision Model](l5-biomedical-decision-model.md)**.
