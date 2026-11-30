"""``actuator search`` — the best-model engine.

Actuator drives an off-the-shelf HPO engine (Optuna) over a recipe's
declared space and builds no sweep engine of its own. What it adds is the honest
selection layer: trials ranked on dev items only, finalists re-seeded, the chosen
run's unseen items read once, the expected best score reported against the trial
budget, and contamination recorded — all in ``search.json``.

Stdlib at import. Optuna (the ``[search]`` extra) is imported inside
:func:`actuator.search.driver.run_search` only; the spec grammar lives with the
other config documents in :mod:`actuator.recipes.search`.
"""
