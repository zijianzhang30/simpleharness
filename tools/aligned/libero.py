"""Compatibility entry for simpleharness.adapters.libero.policy."""
import sys
from simpleharness.adapters.libero import policy as _implementation

sys.modules[__name__] = _implementation
