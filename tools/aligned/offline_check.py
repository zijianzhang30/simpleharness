"""Compatibility entry for experiments.offline_check."""
import sys

if __name__ == "__main__":
    from pathlib import Path
    import runpy
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    runpy.run_module("experiments.offline_check", run_name="__main__")
else:
    from experiments import offline_check as _implementation
    sys.modules[__name__] = _implementation
