# Examples

Runnable Python scripts, `mergekit` configurations, and built-in sample data for Actuator's Python SDK, ML-native closed-loop training control, custom RL environments, and model merging.

For full end-to-end guides, see the [Quickstart](../docs/quickstart.md), [Recipes & YAML Guide](../docs/recipes.md), [Reinforcement Learning Guide](../docs/rl.md), [Agent Harnesses Guide](../docs/harness.md), [Export & Transform Guide](../docs/export.md), and [Python SDK Guide](../docs/python-sdk.md).

---

## Python Scripts

| Script | What it shows | Quick run |
| --- | --- | --- |
| [`attach_control_trl.py`](attach_control_trl.py) | Attaching `ControlConfig` (`SafetyGuard`, `PreservationAnchor`, `AdaptiveKLController`) to any Hugging Face / TRL trainer with `attach_control()`. Runs a zero-GPU local walkthrough when invoked directly. (Early stopping is the trainer's own callback: `actuator train --early-stop`.) | `python examples/attach_control_trl.py` |
| [`custom_rl_env.py`](custom_rl_env.py) | Subclassing `RolloutEnvironment`, registering a custom `env:` environment, and exporting a standalone GRPO reward callable (`examples/custom_rl_env.py:json_answer_reward`). | `python examples/custom_rl_env.py` |

---

## Merge Configurations (`examples/merge/`)

These two files are `mergekit` configurations read unchanged by `actuator merge`, which merges the models they name and judges the result against each parent model. Export any LoRA run as full merged weights first (`actuator export RUN --merged --out RUN/merged`), then run `actuator merge FILE --out DIR [--data my-eval.jsonl]`.

| File | Method | Highlights |
| --- | --- | --- |
| [`merge-slerp-qwen3-8b.yaml`](merge/merge-slerp-qwen3-8b.yaml) | SLERP (`mergekit`) | Layer-wise attention/MLP interpolation + parent Verdict |
| [`merge-ties-llama3.1-8b.yaml`](merge/merge-ties-llama3.1-8b.yaml) | TIES (`mergekit`) | Sign-consensus multi-model merge + parent Verdict |

---

## Built-In Sample Data (`example:tiny-sft`)

Use the built-in `example:tiny-sft` sample (128 distinct short question-and-answer rows bundled inside the wheel) for zero-setup SFT and distillation smoke runs:

```bash
actuator train example:tiny-sft --model Qwen/Qwen3-4B --out runs/tiny-sft
```

---

## Production Recipes & Notebooks

- **34 ready-to-run YAML recipes** (SFT, Vision, DPO/KTO/ORPO, GRPO/Agentic RL, Distillation, and Agent Harnesses — every file runnable with `actuator run`): run `actuator recipes list` or browse [recipes/catalog/](../recipes/catalog/README.md).
- **12 free 1-click Colab notebooks**: browse [notebooks/](../notebooks/README.md).
