#!/usr/bin/env python3
import importlib
mods = ["numpy", "torch", "pandas", "matplotlib", "tiktoken", "transformers",
        "datasets", "sentencepiece", "safetensors", "huggingface_hub", "peft",
        "trl", "accelerate", "scipy", "sklearn", "pytest"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        v = getattr(mod, "__version__", "?")
        print("  %-20s %s" % (m, v))
    except Exception:
        print("  %-20s MISSING" % m)
