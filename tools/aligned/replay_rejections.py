"""Compatibility entry for experiments.replay_rejections."""
import sys

if __name__ == "__main__":
    from pathlib import Path
    import runpy
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    runpy.run_module("experiments.replay_rejections", run_name="__main__")
else:
    from experiments import replay_rejections as _implementation
    sys.modules[__name__] = _implementation
