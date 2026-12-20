# Track 5: Model Showcases ("How We Trained It — And You Can Too")

*Actuator University · [Back to University Hub](../index.md)*

---

## The Showcase Standard

Every open-weight model released by Iluvatar Labs earns a Model Showcase guide here once — and **only** once — its complete training recipe, dataset specification, hardware receipt, and paired Before/After Verdict reproduce end-to-end inside shipped Actuator code.

We do not publish reconstructed recipes for models trained outside Actuator, and we do not print unverified claims as reproducible results. Each showcase follows the exact same six-part format as every other Actuator University guide:

1. **The Outcome & Hardware Receipt:** Exact base model, final checkpoint, hardware, wall-clock time, peak VRAM, and paired Before/After Verdict (with per-category breakdowns, never averages hiding regressions).
2. **Quick Start:** One `actuator run` command fetching the exact catalog YAML recipe.
3. **Recipe & Data (With Licence):** Every training and evaluation dataset pinned with exact version and verified licence.
4. **Eval & Verdict:** Exact unseen evaluation packs, statistical significance (`McNemar p` / `Wilcoxon p` / bootstrap 95% CI), and general capability canary.
5. **Where It Loses:** Honest failure cases, out-of-domain limits, and known trade-offs.
6. **Reproduce:** Exact CLI recipe, Colab notebook (where hardware fits), and coding-agent runbook prompt.

---

## What Belongs in a Showcase

When an open-weight release reproduces end-to-end inside shipped Actuator code with a sealed Verdict receipt, its full recipe, pinned datasets, hardware receipt, and failure analysis are published directly on this page so any user can rerun the exact pipeline on their own hardware.

---

## Want to Build Your Own Showcase-Grade Release?

Every building block used in our upcoming releases is already in Actuator today:

- Start with [General Post-Training & Data Curation](../general/index.md) for data hygiene, calibration, and hardware sizing.
- Use [Shrink & Certify](../compression/index.md) to ship 4–12 GB GGUF, MLX, or vLLM checkpoints with sealed Quantized Verdicts.
- Follow the [8-Point Scientific Rigor Checklist](../life-sciences/index.md#the-8-point-scientific-rigor-checklist) for biomedical and scientific models.
- Audit safety, over-refusal, and values with [Safety, Values & Preference](../safety-and-preference/index.md).
