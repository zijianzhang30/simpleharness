"""Compatibility entry for experiments.dojo_batch."""
import sys

if __name__ == "__main__":
    from pathlib import Path
    import runpy
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    runpy.run_module("experiments.dojo_batch", run_name="__main__")
else:
    from experiments import dojo_batch as _implementation
    sys.modules[__name__] = _implementation
