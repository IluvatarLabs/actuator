"""Host adapters — the trainer- and inference-coupled edge of Actuator.

Adapters connect Actuator's stdlib-first recipes, evaluation, and optional
ML-native control hooks to concrete training and inference backends (TRL,
Unsloth, MLX, Transformers, llm-compressor) while keeping base imports
lightweight.
"""
