# Actuator University: Scientific AI & Life Sciences Track

*Actuator University · [Back to University Hub](../index.md)*

**Post-train private lab assistants, citation-grounded literature models, reproducible statistical coders, RDKit chemistry designers, calibrated biomedical decision models, pathology vision models, and assay variant rankers — verified by deterministic scientific checkers and held-out Verdicts.**

Scientific AI fails hardest when models sound fluent while fabricating DOIs, dropping units, inventing invalid SMILES strings, leaking test splits, or expressing 99% confidence on missing evidence. Actuator ships built-in scientific verification blocks so you never grade scientific models on vibes alone:

- **`env:sci-provenance`** — Zero-dependency grounded literature verifier: hard zero (`0.0`) on any fabricated citation ID, DOI, or PMID; numeric drift checks on reported p-values, sample sizes, and percentages; strict abstention grading when evidence is missing.
- **`env:sci-code`** — Hardened Docker-isolated scientific Python sandbox (`ACTUATOR_PYTHON_EXEC_DOCKER=1` for fail-closed execution) with out-of-child `allclose`, `table_close`, `stats_close`, and deterministic `reproducible` assertions.
- **`env:sci-chem`** — RDKit-verified canonical SMILES, physicochemical descriptor bounds (`MW`, `LogP`, `TPSA`, `HBD`, `HBA`, `QED`), SMARTS substructure constraints, and exact atom + net-charge reaction stoichiometry.
- **`env:sci-math`** — Symbolic equivalence (`SymPy`), significant-figure checking, and dimensional / SI unit verification (`Pint`) with strict anti-DoS AST guards.
- **`--canary science` & `--eval epistemic`** — Paired scientific capability retention, 10-bin Expected Calibration Error (ECE), multiclass Brier score, and a 2×2 Abstention-vs.-Confabulation matrix measured deterministically via exact log-probabilities.
- **`kind: reward` (`AutoModelForSequenceClassification`, `num_labels=1`)** — Direct scalar scoring head for ranking experimental assay variants in a design–build–test–learn loop.

---

## Install Scientific Verification Extras

```bash
uv pip install "actuator-train[cuda,rl,science,documents]"
# Apple Silicon Mac (for SFT, DPO, ES, provenance & epistemic eval):
# uv pip install "actuator-train[mlx,science,documents]"
```

The `[science]` extra installs `sympy`, `pint`, `rdkit`, and `scipy` lazily where needed (`env:sci-provenance` and `--eval epistemic` need zero extra packages beyond core Actuator).

---

## Curriculum

| # | Guide | Method & Verifier | Primary Dataset & License | Starter Recipe |
| --- | --- | --- | --- | --- |
| 1 | **[Lab Protocols & SOPs to a Private Assistant](l1-lab-protocols-assistant.md)** | Verified document Q&A + PII scan + QLoRA SFT | Your lab SOPs (yours) + optional external `futurehouse/lab-bench` ProtocolQA (**CC-BY-SA-4.0 — download it yourself**) | `sft/qwen3-4b-qlora` · `science/lit-qa-grounded-sft` |
| 2 | **[Literature Q&A That Cites and Abstains](l2-literature-qa-citations.md)** | SFT → GRPO with `env:sci-provenance` + `--canary science` | `qiaojin/PubMedQA` (**MIT**) | `science/lit-qa-grounded-sft` |
| 3 | **[Valid Hypothesis Tests by Reinforcement Learning](l3-hypothesis-tests-rl.md)** | GRPO with `env:sci-code` (Docker-isolated `stats_close` / `reproducible`) | Simulated statistical tasks with known effects + unseen eval on `May2222/P-Bench` (**CC-BY-4.0**) | `science/sci-code-grpo` |
| 4 | **[Chemistry & Molecular Design with RDKit Rewards](l4-chemistry-rdkit-rl.md)** | GRPO with `env:sci-chem` (RDKit SMILES, descriptors, stoichiometry) | `futurehouse/ether0-benchmark` (**CC-BY-4.0**) | `science/sci-chem-grpo` |
| 5 | **[A Biomedical Decision Model](l5-biomedical-decision-model.md)** | QLoRA SFT + `--eval epistemic` (ECE, Brier, abstention matrix) | `openlifescienceai/medmcqa` (**Apache-2.0**) | `sft/qwen3.5-4b-qlora` · `science/hypothesis-evidence-dpo` |
| 6 | **[Pathology Figure Questions (Vision QLoRA)](l6-pathology-vision-qa.md)** | Vision-Language QLoRA + held-out multiple-choice Verdict | `lighteternal/tissuedecision-data` (**CC-BY-SA-4.0 — download it yourself**; some labels model-written) | `vision/qwen2.5-vl-7b-qlora` · `vision/qwen3.5-4b-vision-qlora` |
| 7 | **[Rank Your Assay's Variants (Design–Build–Test–Learn)](l7-assay-variant-ranking.md)** | Pairwise assay table → `kind: reward` scoring head → held-out ranking agreement | Your experimental sequence & measurement CSV/JSONL (yours) | `kind: reward` + `actuator search` |

---

## Strict Dataset License Hygiene

- **Permissive defaults only:** Built-in starter examples and default public datasets in this track carry verified permissive licenses (**MIT**, **Apache-2.0**, or **CC-BY-4.0**).
- **Explicit download-it-yourself labeling:** Share-alike (**CC-BY-SA-4.0**) datasets such as `futurehouse/lab-bench` (ProtocolQA) and `lighteternal/tissuedecision-data` are never bundled, redistributed, or silently pulled as defaults; guides clearly instruct you to download them yourself if their license fits your use. Research-only sets (such as `lighteternal/biodecision-v2-data`) are excluded from defaults entirely.
- **Research & educational boundary:** Biomedical and pathology tutorials demonstrate open-weight training and calibration mechanics for research workflows — they are **not** clinical decision systems or medical advice.

---

## Paired Verdict on Every Run

Every guide in this track trains on your data and scores the original base model against your trained checkpoint on strictly unseen examples (`actuator explain <run_dir> --plain` / `receipt.json`), combining deterministic scientific checkers (`env:sci-*`), epistemic calibration, and scientific canaries so you judge real gains before exporting.
