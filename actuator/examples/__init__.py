"""Example data shipped inside the wheel, so a first run needs no clone.

``tiny-sft.jsonl`` is a byte-identical copy of the repository's ``examples/data/tiny-sft.jsonl``:
128 distinct everyday questions with short answers (``{"prompt": ..., "completion": ...}``), written
for Actuator, so a sample run trains and is judged as a person's own question-and-answer data is,
the checked replies included. It is the app's Try the Sample and the data the README's install check
(``actuator train --data example:tiny-sft`` on the test model) uses. The ``packages = ["actuator"]``
line in ``pyproject.toml`` ships every file under the package, the mechanism the probe packs already
use, and ``importlib.resources.files("actuator.examples") / "tiny-sft.jsonl"`` locates it in any
install.

``agent-tasks/`` holds three tiny BenchFlow ``task.md`` tasks (``transform.external_agent.tasks:
example:agent-tasks``) and ``simple_agent.py`` the smallest real agent that plays them
(``python -m actuator.examples.simple_agent``), so ``rl/grpo-external-agent-proxy.yaml`` runs as
written.

``tiny-kernel-sft.jsonl`` and ``tiny-kernel-dpo.jsonl`` hold byte-identical copies of
``examples/tiny-kernel-sft.jsonl`` and ``examples/tiny-kernel-dpo.jsonl``: six Apache-2.0
``env:kernel-bench`` kernel optimization SFT rows and six execution-outcome DPO pairs used by
``recipes/catalog/rsi/selfforge-kernel-rsi.yaml`` (``example:tiny-kernel-sft`` and
``example:tiny-kernel-dpo``).

``specialist-triage.jsonl`` and ``specialist-router.jsonl`` hold ACL-tagged starter rows for the
frozen-backbone specialist pipelines (``example:specialist-triage`` and
``example:specialist-router``) used by ``recipes/catalog/specialist/decision-triage-pipeline.yaml``
and ``recipes/catalog/specialist/router-pareto-pipeline.yaml``.
"""
