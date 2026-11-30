"""Host adapters — the torch/trainer-coupled edge of the system.

Host adapters live here, not under ``actuator/contract``, and the reason is the
import wall itself: ``actuator/contract`` is stdlib-pure so that the kernel and the
contract stay testable in milliseconds without a GPU stack, and a TRL adapter
necessarily imports torch and trl. Putting it inside ``contract`` would make the
wall decorative.

The rule that actually matters is enforced: **adapters import
``actuator.contract`` and nothing deeper.** No adapter may import
``actuator.core`` (a hard rule of the project, enforced by ``tests/test_import_purity.py``).
"""
