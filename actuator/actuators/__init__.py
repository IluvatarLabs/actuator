"""Writing a trained model out: :mod:`~actuator.actuators.export` (the fail-closed seam every
export format publishes through), :mod:`~actuator.actuators.quantize` (each format
``actuator export`` writes) and :mod:`~actuator.actuators.hub` (``actuator push``).

The package carries **no imports of its own** for the same reason
:mod:`actuator.sensors` does not — importing ``actuator.actuators`` must not pull a
dependency into a process that only wanted to read a recipe, and a re-exporting
``__init__`` is precisely the coupling that forces one on every consumer.

**Where the boundary sits.** Nothing here owns a control law, a setpoint or a
cadence — those are ``actuator/core``, reached only through ``actuator/contract``.
"""
