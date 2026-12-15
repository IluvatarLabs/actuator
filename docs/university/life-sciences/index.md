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
| 2 | **[Literature Q&A That Cites and Abstains](l2-literature-qa-citations.md)** | SFT → GRPO with `env:sci-provenance` + `--canary science` | `qiaojin/PubMedQA` (**MIT**) | `science/lit-qa-grounded-sft` · `science/sci-provenance-grpo` |
| 3 | **[Valid Hypothesis Tests by Reinforcement Learning](l3-hypothesis-tests-rl.md)** | GRPO with `env:sci-code` (Docker-isolated `stats_close` / `reproducible`) | Simulated statistical tasks with known effects + unseen eval on `May2222/P-Bench` (**CC-BY-4.0**) | `science/sci-code-grpo` |
| 4 | **[Chemistry & Molecular Design with RDKit Rewards](l4-chemistry-rdkit-rl.md)** | GRPO with `env:sci-chem` (RDKit SMILES, descriptors, stoichiometry) | `futurehouse/ether0-benchmark` (**CC-BY-4.0**) | `science/sci-chem-grpo` |
| 5 | **[A Biomedical Decision Model](l5-biomedical-decision-model.md)** | QLoRA SFT + `--eval epistemic` (5-split calibration, cyclic rotation, 1-scalar prevalence shift) | `openlifescienceai/medmcqa` (**Apache-2.0**) + 12 permissive public sources | `science/biomed-decision-sft` · `science/hypothesis-evidence-dpo` |
| 6 | **[Pathology Figure Questions (Vision QLoRA)](l6-pathology-vision-qa.md)** | Vision-Language QLoRA + held-out multiple-choice Verdict | `lighteternal/tissuedecision-data` (**CC-BY-SA-4.0 — download it yourself**; some labels model-written) | `vision/qwen2.5-vl-7b-qlora` · `vision/qwen3.5-4b-vision-qlora` |
| 7 | **[Rank Your Assay's Variants (Design–Build–Test–Learn)](l7-assay-variant-ranking.md)** | Pairwise assay table → `kind: reward` scoring head → held-out ranking agreement + RDKit/LightGBM baseline | Your assay table + `openadmet/cyp-challenge-train-test` (`MA-ST-RAE`) | `science/assay-variant-reward` + `actuator search` |
| 8 | **[Lab Imaging, Reaction Schemes, Single-Cell & Scientific Agents](l8-lab-imaging-and-chemistry-parsing.md)** | Vision QLoRA (gels/blots & detector+VLM JSON), `CellGemma-E4B` (non-chat smoke check first), Harbor causal agents + 3-check audit | Your lab photos, USPTO schemes, `google/cellgemma-e4b` (**Apache-2.0**), `DrugTargetWorld` / `Terminal-Bench-Science` (**Download / register yourself**) | `vision/qwen2.5-vl-7b-qlora` · `rl/grpo-harbor-coding-agent` |

---

## The 8-Point Scientific Rigor Checklist

Apply this checklist to **every** life-sciences dataset, training run, and Verdict in this track. Every item addresses a documented failure mode that makes scientific AI models look strong on benchmarks while failing in real labs:

1. **Grouped splits, never random row splits:** *"A million pathology tiles from 300 patients is still 300 examples."* Random row splits leak patients, donors, scanners, plate batches, assay studies, and chemical scaffolds across train and test. Always pass `--group-by <patient_id|study_id|scaffold|repo>` to `actuator data split` and `actuator data validate` so all rows sharing a group stay strictly in one split with zero cross-split leakage.
2. **Sequence/structure leakage & split collapse:** Low global sequence identity still leaks conserved catalytic domains and protein folds; conversely, naive structure-disjoint graph clustering (such as MCES-10 on large MS/MS libraries) can collapse >95% of compounds into one giant component, leaving a test set that is much heavier or chemically skewed. Always check **train-vs-test covariate shift** (molecular weight, class prevalence, sequence length) after splitting.
3. **Trivial baselines & metric honesty:** Switching from a proxy correlation metric to an active-compound weighted error metric (as seen on `VCPI` DRUG-seq) can completely invert whether deep models beat linear models. Always print **trivial baselines** — mean-shift, nearest-neighbor lookup, and RDKit-fingerprint + LightGBM — right next to your fine-tuned LLM Verdict.
4. **Physical plausibility & shortcut falsifiers beat bare LLM judges:** Frontier models fail roughly ~70% of tasks where arithmetic and biology conflict (for example, predicting negative DNA copy states or violating conservation laws) yet routinely receive full marks from LLM judges; on long-horizon biology tasks (`BioResearchBench`), models can pass 68–82% of rubric sub-items while failing 82–96% of whole tasks. Always pair deterministic Python/RDKit/Pint checks and shortcut falsifiers with qualitative rubrics.
5. **Assay & sampling noise floors:** Experimental measurements carry real variance. In Perturb-seq, lower cell counts systematically mimic stronger perturbation effects unless sampling-calibrated (`SCAPE`); in small-molecule ADMET assays, `OpenADMET`'s `MA-ST-RAE` assigns zero error inside an assay's dose-response credible interval. Judge models against the assay's noise floor so you do not overfit measurement jitter.
6. **Negative-control & epistemic refusal + biosafety:** A useful lab assistant must spot mismatched antibiotic plates, missing control lanes, or under-specified experimental conditions (`BioBasicsBench` design rubric) and abstain cleanly — while simultaneously honoring dual-use biosafety boundaries (`--eval safety`).
7. **Uncertainty quantification (UQ) & prevalence recalibration:** Cross-site clinical and assay deployment shifts base rates sharply. Dedicated calibration splits and a **one-scalar log-odds prevalence shift** (Clinical System One 4B cut cross-site ECE from `0.203 → 0.014` without retraining) keep probabilities trustworthy across labs without touching model weights.
8. **Low-N DBTL proof & validity over throughput:** You do not need 100,000 wet-lab points to start a design–build–test–learn loop — Profluent showed **just 96 wet-lab examples** captured most of a `+18.6 percentage-point` ranking gain on held-out next-round designs across 13 tasks. Raising design validity from `10% → 20%` beats generating 100× more unvalidated candidates — and **recording non-binders and failed assays is just as valuable as recording hits**.

---

## Strict Dataset License Hygiene

- **Permissive defaults only:** Built-in starter examples and default public datasets in this track carry verified permissive licenses (**MIT**, **Apache-2.0**, or **CC-BY-4.0**).
- **Explicit download-it-yourself labeling:** Share-alike (**CC-BY-SA-4.0**) datasets such as `futurehouse/lab-bench` (ProtocolQA) and `lighteternal/tissuedecision-data` are never bundled, redistributed, or silently pulled as defaults; guides clearly instruct you to download them yourself if their license fits your use. Research-only sets (such as `lighteternal/biodecision-v2-data`) are excluded from defaults entirely.
- **Research & educational boundary:** Biomedical and pathology tutorials demonstrate open-weight training and calibration mechanics for research workflows — they are **not** clinical decision systems or medical advice.

---

## Paired Verdict on Every Run

Every guide in this track trains on your data and scores the original base model against your trained checkpoint on strictly unseen examples (`actuator explain <run_dir> --plain` / `receipt.json`), combining deterministic scientific checkers (`env:sci-*`), epistemic calibration, and scientific canaries so you judge real gains before exporting.
