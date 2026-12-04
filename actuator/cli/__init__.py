"""``actuator`` — the command-line front door.

Primary commands (10 verbs):

    actuator ui                          open the web UI in your browser
    actuator train DATA [flags]          auto-fit hardware, train, and compute a Verdict
    actuator run RECIPE.yaml [flags]     execute a YAML recipe end-to-end
    actuator chat MODEL [--compare]      talk to a model or compare against its base
    actuator export MODEL --out DIR      export to GGUF/Ollama, vLLM, MLX, torchao, or adapter
    actuator eval MODEL --eval SPEC      score a model or judge it against another
    actuator push ARTIFACT --repo ID     upload a trained model to Hugging Face Hub
    actuator merge CONFIG.yml --out DIR  merge checkpoints with mergekit and judge the result
    actuator recipes [list | fetch ID]   browse presets and the production YAML catalog
    actuator doctor                      inspect GPUs, VRAM, installed extras, and model fit

More commands: ``abliterate``, ``data``, ``serve``, ``stop``, ``resume``, ``explain``,
``agent-docs``, ``validate``, ``search``, ``watch``.

**Quiet by default; ``--verbose`` prints every detail.**
**Errors are validation errors (exit 2), never tracebacks; internal defects exit 3.**
**No LLM anywhere in ``explain``**: deterministic rendering from the run's recorded bytes.
"""

from actuator.cli._main import build_parser, main

__all__ = ["build_parser", "main"]
