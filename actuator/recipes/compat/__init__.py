"""Whether a recipe, a pipeline or a list of blocks can work, asked before anything runs.

:func:`check` is the one question. A block says what it needs in ``blocks.json``, and the module that
does its work what it cannot do; ``clashes`` holds the choices that cannot go together.
"""

from actuator.recipes.compat.evaluate import check as check, sharing_for as sharing_for
from actuator.recipes.compat.training import veto_requested as veto_requested
from actuator.recipes.traits import (
    ModelTraits as ModelTraits,
    inspect_model_traits as inspect_model_traits,
    traits_from_mapping as traits_from_mapping,
)
