"""Execution backends (plan v2 §3).

``marl.backends.areal`` is the formal training path on AReaL + FSDP2 + vLLM.
The self-written GPU trainer, manual LoRA broadcast and the old 8-GPU launcher
stay available as CPU reference / diagnostics until the new entry point has
passed acceptance, then leave the formal path (plan v2 §3 row
``training/trainer.py``).
"""
