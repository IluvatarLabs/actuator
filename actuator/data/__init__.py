"""The data step: validate, split, decontaminate and generate rows.

Stdlib at import. Its one config document, the generation spec, lives in
:mod:`actuator.recipes.data`. Rows come out in TRL's own dataset formats, which every
trainer the appliance builds reads as they are (:mod:`actuator.data.rows`); generation
runs a local model only (:mod:`actuator.data.generate`). ``actuator data …`` is
:mod:`actuator.data.cli`.
"""
