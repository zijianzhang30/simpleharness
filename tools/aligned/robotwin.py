"""Compatibility entry for simpleharness.adapters.robotwin.policy."""
import sys

if __name__ == "__main__":
    from pathlib import Path
    import runpy
    # This shim has the same name as the simulator package. Drop its own directory.
    here = Path(__file__).resolve().parent
    sys.path[:] = [str(here.parents[1])] + [p for p in sys.path if Path(p).resolve() != here]
    runpy.run_module("simpleharness.adapters.robotwin.policy", run_name="__main__")
else:
    from simpleharness.adapters.robotwin import policy as _implementation
    sys.modules[__name__] = _implementation
