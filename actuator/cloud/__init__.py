"""``actuator.cloud``: the default-deny cost ceiling a recipe may declare.

Compute is local. This package holds the :class:`~actuator.cloud.cost.CostCeiling` the
recipe grammar validates: no spend without an explicit ceiling, and nothing in this tree
spends.
"""

from actuator.cloud.cost import CostCeiling, CostRefusal, require_ceiling

__all__ = ["CostCeiling", "CostRefusal", "require_ceiling"]
