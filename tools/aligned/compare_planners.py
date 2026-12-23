"""Compatibility entry for experiments.compare_planners."""
import sys

if __name__ == "__main__":
    from pathlib import Path
    import runpy
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    runpy.run_module("experiments.compare_planners", run_name="__main__")
else:
    from experiments import compare_planners as _implementation
    sys.modules[__name__] = _implementation
