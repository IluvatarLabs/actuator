"""Example data shipped inside the wheel, so a first run needs no clone.

``tiny-sft.jsonl`` is a byte-identical copy of the repository's
``examples/data/tiny-sft.jsonl`` (128 rows of ``{"text": ...}``), the data the
README's install check (``actuator train --data example:tiny-sft`` on the test model)
uses. The ``packages = ["actuator"]`` line in ``pyproject.toml`` ships every file under the
package, the mechanism the probe packs and workflow templates already use, and
``importlib.resources.files("actuator.examples") / "tiny-sft.jsonl"`` locates it
in any install.
"""
