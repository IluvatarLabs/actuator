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
"""
